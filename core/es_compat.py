"""Elasticsearch 版本兼容层

目的：一套检索代码，7.x / 8.x / 9.x 都能用；启动时自动检测版本，按能力选策略。

版本能力（关键分界）：
| 能力 | 起始版本 |
|---|---|
| `dense_vector` 字段 | 7.3 |
| 近似 kNN 检索（`knn`） | 7.10 |
| kNN 带 filter | 8.2 |
| `retriever` / `rrf`（preview） | 8.14 |
| `retriever.rrf` GA | 8.16 |

策略映射：
- ≥ 8.16 → `native_rrf`（一次请求完成混合检索+融合）
- 8.14–8.15 → `native_rrf_preview`（可用，但预览特性，生产需评估）
- 8.2–8.13 → `app_rrf`（两路查询，应用层 RRF）
- 7.10–8.1 → `app_rrf`（kNN 无 filter，过滤需在应用层做）
- 7.3–7.9 → `script_score`（暴力向量打分，仅小数据量可用）
- < 7.3 → `unsupported`

只支持 Elasticsearch；OpenSearch 的字段类型与 API 不同（`knn_vector`、无 retriever），
检测到会返回 `unsupported_vendor`，需要单独写适配器，不要假装兼容。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import httpx

from core.errors import AppError

logger = logging.getLogger(__name__)

MIN_SUPPORTED = (7, 3, 0)
RECOMMENDED = (8, 16, 0)

_VERSION_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


@dataclass(frozen=True)
class EsInfo:
    version: str
    numbers: Tuple[int, int, int]
    distribution: str = "elasticsearch"


@dataclass(frozen=True)
class EsCapabilities:
    dense_vector: bool
    knn: bool
    knn_filter: bool
    hybrid_rrf: bool
    hybrid_rrf_preview: bool
    script_score: bool
    strategy: str
    note: str


def parse_version(text: str) -> Tuple[int, int, int]:
    """'8.18.1' / '7.17' / '9.0.0-SNAPSHOT' → (major, minor, patch)"""
    match = _VERSION_RE.search(text or "")
    if not match:
        raise ValueError(f"无法解析版本号: {text!r}")
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))


def capabilities(numbers: Tuple[int, int, int], distribution: str = "elasticsearch") -> EsCapabilities:
    major, minor, _ = numbers

    if distribution.lower() != "elasticsearch":
        return EsCapabilities(False, False, False, False, False, False, "unsupported_vendor",
                              "只支持 Elasticsearch；OpenSearch 需单独适配")

    at_least = lambda v: numbers >= v  # noqa: E731

    dense = at_least((7, 3, 0))
    knn = at_least((7, 10, 0))
    knn_filter = at_least((8, 2, 0))
    preview = at_least((8, 14, 0))
    rrf = at_least((8, 16, 0))

    if rrf:
        strategy, note = "native_rrf", "原生 retriever.rrf"
    elif preview:
        strategy, note = "native_rrf_preview", "8.14–8.15 为预览特性，建议升级到 8.16+"
    elif knn:
        strategy, note = "app_rrf", "两路查询 + 应用层 RRF" + ("" if knn_filter else "（过滤需在应用层做）")
    elif dense:
        strategy, note = "script_score", "无近似 kNN，仅适合小数据量"
    else:
        strategy, note = "unsupported", f"最低支持 {'.'.join(map(str, MIN_SUPPORTED))}"

    return EsCapabilities(dense_vector=dense, knn=knn, knn_filter=knn_filter,
                          hybrid_rrf=rrf, hybrid_rrf_preview=preview,
                          script_score=dense, strategy=strategy, note=note)


async def detect(
    es_url: str,
    username: Optional[str] = None,
    password: Optional[str] = None,
    *,
    client: Any = None,
) -> EsInfo:
    """探测 ES 版本：GET / 读 version.number 与 version.distribution"""
    if not es_url:
        raise AppError("ES_NOT_CONFIGURED", "未配置 Elasticsearch 地址", 500)

    owns_client = client is None
    client = client or httpx.AsyncClient(timeout=5.0, trust_env=False)
    auth = (username or "", password or "") if username else None

    try:
        resp = await client.get(f"{es_url.rstrip('/')}/", auth=auth)
    except httpx.HTTPError as e:
        raise AppError("ES_UNAVAILABLE", "Elasticsearch 不可达", 503, cause=e) from e
    finally:
        if owns_client:
            await client.aclose()

    if resp.status_code != 200:
        raise AppError("ES_UNAVAILABLE", f"Elasticsearch 返回 {resp.status_code}", 503)

    payload = resp.json() or {}
    version = payload.get("version") or {}
    number = str(version.get("number") or "")
    distribution = str(version.get("distribution") or "elasticsearch")

    try:
        numbers = parse_version(number)
    except ValueError as e:
        raise AppError("ES_VERSION_UNKNOWN", f"无法识别 Elasticsearch 版本: {number!r}", 502) from e

    info = EsInfo(version=number, numbers=numbers, distribution=distribution)
    caps = capabilities(numbers, distribution)
    logger.info("ES 版本 %s (%s) → 策略 %s：%s", number, distribution, caps.strategy, caps.note)
    return info
