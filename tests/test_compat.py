r"""纯函数测试：ES 版本兼容 + 配置中心合并逻辑

运行：
    .venv\Scripts\python.exe tests\test_compat.py
也兼容 pytest：`pytest tests/test_compat.py`
"""

from __future__ import annotations

import asyncio
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import config_center, nacos_compat  # noqa: E402
from core.config import settings  # noqa: E402
from core.errors import AppError  # noqa: E402
from core.es_compat import EsInfo, capabilities, detect, parse_version  # noqa: E402


def test_parse_version():
    assert parse_version("8.18.1") == (8, 18, 1)
    assert parse_version("7.17") == (7, 17, 0)
    assert parse_version("9.0.0-SNAPSHOT") == (9, 0, 0)
    assert parse_version("8.16.0") == (8, 16, 0)
    try:
        parse_version("unknown")
        raise AssertionError("应当抛 ValueError")
    except ValueError:
        pass


def test_capability_matrix():
    cases = [
        # version, dense, knn, knn_filter, rrf, preview, strategy
        ((7, 2, 0), False, False, False, False, False, "unsupported"),
        ((7, 3, 0), True, False, False, False, False, "script_score"),
        ((7, 9, 0), True, False, False, False, False, "script_score"),
        ((7, 10, 0), True, True, False, False, False, "app_rrf"),
        ((8, 1, 0), True, True, False, False, False, "app_rrf"),
        ((8, 2, 0), True, True, True, False, False, "app_rrf"),
        ((8, 13, 0), True, True, True, False, False, "app_rrf"),
        ((8, 14, 0), True, True, True, False, True, "native_rrf_preview"),
        ((8, 15, 0), True, True, True, False, True, "native_rrf_preview"),
        ((8, 16, 0), True, True, True, True, True, "native_rrf"),
        ((8, 18, 1), True, True, True, True, True, "native_rrf"),
        ((9, 0, 0), True, True, True, True, True, "native_rrf"),
    ]
    for version, dense, knn, knn_filter, rrf, preview, strategy in cases:
        caps = capabilities(version)
        assert caps.dense_vector is dense, version
        assert caps.knn is knn, version
        assert caps.knn_filter is knn_filter, version
        assert caps.hybrid_rrf is rrf, version
        assert caps.hybrid_rrf_preview is preview, version
        assert caps.strategy == strategy, (version, caps.strategy)


def test_opensearch_is_not_silently_treated_as_es():
    caps = capabilities((2, 11, 0), distribution="opensearch")
    assert caps.strategy == "unsupported_vendor"
    assert caps.hybrid_rrf is False


class _FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload or {}

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, response=None, error: Exception | None = None):
        self._response = response
        self._error = error

    async def get(self, url, auth=None):
        if self._error:
            raise self._error
        return self._response

    async def aclose(self):
        return None


def test_detect_ok():
    client = _FakeClient(_FakeResponse(200, {"version": {"number": "8.18.1"}}))
    info = asyncio.run(detect("http://localhost:9200", client=client))
    assert isinstance(info, EsInfo)
    assert info.numbers == (8, 18, 1)
    assert capabilities(info.numbers).strategy == "native_rrf"


def test_detect_errors():
    for client, code in [
        (_FakeClient(_FakeResponse(503)), "ES_UNAVAILABLE"),
        (_FakeClient(_FakeResponse(200, {"version": {"number": "weird"}})), "ES_VERSION_UNKNOWN"),
    ]:
        try:
            asyncio.run(detect("http://localhost:9200", client=client))
            raise AssertionError("应当抛 AppError")
        except AppError as e:
            assert e.code == code, e.code


def test_config_center_merge():
    original = settings.HISTORY_TOKEN_BUDGET
    os.environ.pop("HISTORY_TOKEN_BUDGET", None)
    try:
        applied = config_center.apply_overrides({
            "HISTORY_TOKEN_BUDGET": "1234",     # 数字字符串 → int
            "NOT_A_FIELD": "x",                  # 未知键忽略
            "MAX_HISTORY_LENGTH": "bad",         # 类型错忽略
        })
        assert "HISTORY_TOKEN_BUDGET" in applied
        assert settings.HISTORY_TOKEN_BUDGET == 1234
        assert "NOT_A_FIELD" not in applied
        assert "MAX_HISTORY_LENGTH" not in applied

        # 环境变量优先
        os.environ["HISTORY_TOKEN_BUDGET"] = "999"
        applied2 = config_center.apply_overrides({"HISTORY_TOKEN_BUDGET": "1"})
        assert applied2 == []
        assert settings.HISTORY_TOKEN_BUDGET == 1234
    finally:
        os.environ.pop("HISTORY_TOKEN_BUDGET", None)
        settings.HISTORY_TOKEN_BUDGET = original


class _Resp:
    def __init__(self, status, text="", json_body=None):
        self.status_code = status
        self.text = text
        self._json = json_body

    def json(self):
        if self._json is None:
            raise ValueError("not json")
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _NacosV3:
    """模拟 Nacos 3.x：v3/client 返回 JSON，v1 路径 404"""

    def __init__(self):
        self.calls = []

    async def get(self, url, params=None):
        self.calls.append(("GET", url, params))
        if "/nacos/v3/client/cs/config" in url:
            if params and params.get("dataId") == nacos_compat.PROBE_DATA_ID:
                return _Resp(200, json_body={"code": 20004, "data": None})
            return _Resp(200, json_body={"code": 0, "data": {"content": '{"HISTORY_TOKEN_BUDGET": 1800}'}})
        return _Resp(404, text="not found")

    async def post(self, url, data=None, headers=None):
        self.calls.append(("POST", url, data, headers))
        return _Resp(200, json_body={"code": 0, "data": True})


class _NacosV1:
    """模拟 Nacos 1.x/2.x：v1 返回纯文本，v3 路径 404"""

    async def get(self, url, params=None):
        if "/nacos/v3/client/cs/config" in url:
            return _Resp(404, text="nf")
        return _Resp(200, text='{"MAX_HISTORY_LENGTH": 42}')

    async def post(self, url, data=None, headers=None):
        return _Resp(200, text="true")


def test_nacos_v3_read_and_publish():
    client = _NacosV3()
    info = asyncio.run(nacos_compat.detect(client, "127.0.0.1:8848"))
    assert info.style == "v3"
    content = asyncio.run(nacos_compat.read_config(client, info, "d.json", "DEFAULT_GROUP"))
    assert content == '{"HISTORY_TOKEN_BUDGET": 1800}'

    asyncio.run(nacos_compat.publish_config(
        client, info, "d.json", "DEFAULT_GROUP", "{}",
        identity_key="serverIdentity", identity_value="x",
    ))
    post = [c for c in client.calls if c[0] == "POST"][-1]
    assert post[1].endswith("/nacos/v3/admin/cs/config")
    assert post[3].get("serverIdentity") == "x"


def test_nacos_v1_read():
    client = _NacosV1()
    info = asyncio.run(nacos_compat.detect(client, "http://10.0.0.1:8848", namespace="dev"))
    assert info.style == "v1"
    content = asyncio.run(nacos_compat.read_config(client, info, "d.json", "DEFAULT_GROUP", namespace="dev"))
    assert content == '{"MAX_HISTORY_LENGTH": 42}'


def test_nacos_server_normalize():
    assert nacos_compat.normalize_server("127.0.0.1:8848") == "http://127.0.0.1:8848"
    assert nacos_compat.normalize_server("https://nacos.local/") == "https://nacos.local"
    try:
        nacos_compat.normalize_server("")
        raise AssertionError("应当抛错")
    except AppError as e:
        assert e.code == "NACOS_NOT_CONFIGURED"

def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
