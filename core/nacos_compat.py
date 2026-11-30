"""Nacos 兼容层（1.x / 2.x / 3.x）

为什么要兼容：Nacos 3.x 把 v1 开放 API 关掉了（`/nacos/v1/cs/configs` 404），
配置读取改到 `/nacos/v3/client/cs/config`，发布改到 `/nacos/v3/admin/cs/config`
（后者需要服务端身份头）。而 1.x/2.x 仍是 v1。

三个动作，按探测结果分派：

| 动作 | 1.x / 2.x | 3.x |
|---|---|---|
| 读配置 | `GET /nacos/v1/cs/configs`（纯文本） | `GET /nacos/v3/client/cs/config`（JSON） |
| 发布 | `POST /nacos/v1/cs/configs`（form） | `POST /nacos/v3/admin/cs/config`（form + 身份头） |
| 登录 | `POST /nacos/v1/auth/login` | `POST /nacos/v3/auth/user/login`（若开启鉴权） |

探测不猜版本号：直接打一次"读不存在配置"的请求——
- 返回 JSON（`code` 字段）=> 3.x
- 返回 404 纯文本 => 1.x/2.x
这样不依赖 `/console/server/state` 这类随版本迁移的接口。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from core.errors import AppError

logger = logging.getLogger(__name__)

PROBE_DATA_ID = "__knowbase_probe__"


@dataclass(frozen=True)
class NacosInfo:
    server: str        # 归一化后的 http://host:port
    style: str         # "v3" | "v1"
    token: Optional[str] = None


def normalize_server(server: str) -> str:
    server = (server or "").strip().rstrip("/")
    if not server:
        raise AppError("NACOS_NOT_CONFIGURED", "未配置 Nacos 地址", 500)
    if not server.startswith(("http://", "https://")):
        server = "http://" + server
    return server


def _namespace(style: str, namespace: str) -> str:
    """v3 用 namespaceId（public 为默认）；v1 用 tenant，空串表示 public"""
    if style == "v3":
        return namespace or "public"
    return namespace or ""


async def _v3_like(resp: httpx.Response) -> bool:
    """v3 的读接口无论命中与否都返回 JSON；v1 未命中是 404 纯文本"""
    try:
        body = resp.json()
    except Exception:  # noqa: BLE001
        return False
    return isinstance(body, dict) and "code" in body


async def detect(client: httpx.AsyncClient, server: str, namespace: str = "",
                 username: str = "", password: str = "") -> NacosInfo:
    base = normalize_server(server)

    # 1) 先按 v3 探一次
    try:
        resp = await client.get(
            f"{base}/nacos/v3/client/cs/config",
            params={"dataId": PROBE_DATA_ID, "groupName": "DEFAULT_GROUP", "namespaceId": namespace or "public"},
        )
    except httpx.HTTPError as e:
        raise AppError("NACOS_UNAVAILABLE", f"Nacos 不可达: {base}", 503, cause=e) from e

    if await _v3_like(resp):
        token = await _login(client, base, "v3", username, password)
        return NacosInfo(server=base, style="v3", token=token)

    # 2) 再按 v1 探
    try:
        resp = await client.get(
            f"{base}/nacos/v1/cs/configs",
            params={"dataId": PROBE_DATA_ID, "group": "DEFAULT_GROUP", "tenant": namespace or ""},
        )
    except httpx.HTTPError as e:
        raise AppError("NACOS_UNAVAILABLE", f"Nacos 不可达: {base}", 503, cause=e) from e

    if resp.status_code in (200, 404, 400):
        token = await _login(client, base, "v1", username, password)
        return NacosInfo(server=base, style="v1", token=token)

    raise AppError("NACOS_UNSUPPORTED", f"无法识别的 Nacos 响应: {resp.status_code}", 502)


async def _login(client: httpx.AsyncClient, base: str, style: str,
                 username: str, password: str) -> Optional[str]:
    """开启鉴权时取 accessToken；未配置账号则不登录（Nacos 3 用服务端身份头写配置）"""
    if not username:
        return None
    path = "/nacos/v3/auth/user/login" if style == "v3" else "/nacos/v1/auth/login"
    try:
        resp = await client.post(f"{base}{path}", data={"username": username, "password": password})
        if resp.status_code == 200:
            return (resp.json() or {}).get("accessToken")
        logger.warning("Nacos 登录失败（%s）: %s", style, resp.status_code)
    except httpx.HTTPError as e:
        logger.warning("Nacos 登录请求失败: %s", e)
    return None


async def read_config(client: httpx.AsyncClient, info: NacosInfo, data_id: str,
                      group: str, namespace: str = "") -> Optional[str]:
    """读配置内容；不存在返回 None"""
    if info.style == "v3":
        params: dict[str, Any] = {"dataId": data_id, "groupName": group,
                                  "namespaceId": _namespace("v3", namespace)}
        if info.token:
            params["accessToken"] = info.token
        resp = await client.get(f"{info.server}/nacos/v3/client/cs/config", params=params)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        body = resp.json() or {}
        if body.get("code") not in (0, 200, 20004):
            logger.warning("Nacos v3 返回异常: %s", body.get("message"))
            return None
        data = body.get("data")
        return (data or {}).get("content") if data else None

    params = {"dataId": data_id, "group": group, "tenant": _namespace("v1", namespace)}
    if info.token:
        params["accessToken"] = info.token
    resp = await client.get(f"{info.server}/nacos/v1/cs/configs", params=params)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.text or None


async def publish_config(client: httpx.AsyncClient, info: NacosInfo, data_id: str,
                         group: str, content: str, namespace: str = "",
                         identity_key: str = "", identity_value: str = "") -> None:
    """发布配置（初始化/自检用）。3.x 需要服务端身份头，1.x/2.x 直接 form 提交"""
    if info.style == "v3":
        form = {"dataId": data_id, "groupName": group,
                "namespaceId": _namespace("v3", namespace), "type": "json", "content": content}
        headers = {}
        if info.token:
            form["accessToken"] = info.token
        elif identity_key and identity_value:
            headers[identity_key] = identity_value
        resp = await client.post(f"{info.server}/nacos/v3/admin/cs/config", data=form, headers=headers)
    else:
        form = {"dataId": data_id, "group": group, "content": content,
                "tenant": _namespace("v1", namespace)}
        if info.token:
            form["accessToken"] = info.token
        resp = await client.post(f"{info.server}/nacos/v1/cs/configs", data=form)

    resp.raise_for_status()
    body: Any
    try:
        body = resp.json()
    except Exception:  # noqa: BLE001
        body = {"raw": resp.text}
    if isinstance(body, dict) and body.get("code") not in (None, 0, 200):
        raise AppError("NACOS_PUBLISH_FAILED", f"Nacos 发布失败: {body.get('message')}", 502)
