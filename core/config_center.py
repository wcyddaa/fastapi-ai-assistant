"""配置中心（Nacos，兼容 1.x / 2.x / 3.x）

优先级（从高到低）：**环境变量 > Nacos > 代码默认值/.env**

- `NACOS_SERVER` 为空 => 不启用，本地开发零依赖；
- 版本由 `core.nacos_compat` 自动探测（v3 读 `/nacos/v3/client/cs/config`，v1 读 `/nacos/v1/cs/configs`）；
- 拉取失败/不可达 **不阻断启动**，回落本地配置；
- 只覆盖 `Settings` 已声明字段，拼错/类型错的键忽略并告警；
- 密钥类字段（*KEY*/*PASSWORD*/*TOKEN*）日志打码。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List

import httpx

from core import nacos_compat
from core.config import Settings, settings

logger = logging.getLogger(__name__)

# 只对"以密钥类词结尾"的字段打码，避免把 HISTORY_TOKEN_BUDGET 这类额度字段误伤
_MASK_SUFFIXES = ("KEY", "PASSWORD", "SECRET", "APIKEY", "TOKEN")


def _mask(name: str, value: Any) -> Any:
    if name.upper().endswith(_MASK_SUFFIXES) and value:
        text = str(value)
        return text[:3] + "***" if len(text) > 6 else "***"
    return value


def _coerce(name: str, raw: Any) -> Any:
    """按 Settings 声明的类型做最小转换；失败则抛错（宁可不生效，也不要带病运行）"""
    field = Settings.model_fields.get(name)
    if field is None:
        raise KeyError(name)
    annotation = field.annotation
    if annotation is bool:
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    if annotation is int:
        return int(raw)
    if annotation is float:
        return float(raw)
    return str(raw)


def apply_overrides(overrides: Dict[str, Any]) -> List[str]:
    """把远程配置写进 settings；环境变量已显式设置的键不覆盖"""
    applied: List[str] = []
    for name, raw in (overrides or {}).items():
        if name not in Settings.model_fields:
            logger.warning("配置中心返回未知键，已忽略: %s", name)
            continue
        if name in os.environ:
            logger.info("配置中心键 %s 被环境变量覆盖，跳过", name)
            continue
        try:
            value = _coerce(name, raw)
        except (TypeError, ValueError) as e:
            logger.warning("配置中心键 %s 类型不合法(%s)，已忽略", name, e)
            continue
        setattr(settings, name, value)
        applied.append(name)
        logger.info("配置中心生效: %s = %s", name, _mask(name, value))
    return applied


async def _fetch_remote() -> tuple[str, str]:
    """返回 (nacos 风格, 原始内容)"""
    async with httpx.AsyncClient(timeout=settings.NACOS_TIMEOUT_SECONDS, trust_env=False) as client:
        info = await nacos_compat.detect(
            client,
            settings.NACOS_SERVER,
            namespace=settings.NACOS_NAMESPACE,
            username=settings.NACOS_USERNAME,
            password=settings.NACOS_PASSWORD,
        )
        content = await nacos_compat.read_config(
            client, info,
            data_id=settings.NACOS_DATA_ID,
            group=settings.NACOS_GROUP,
            namespace=settings.NACOS_NAMESPACE,
        )
    return info.style, content or ""


async def bootstrap() -> List[str]:
    """启动时拉一次远程配置；返回实际生效的键"""
    if not settings.NACOS_SERVER:
        return []

    try:
        style, raw = await _fetch_remote()
    except Exception as e:  # noqa: BLE001 - 配置中心不可用不应阻断启动
        logger.warning("配置中心不可用，使用本地配置: %s", e)
        return []

    logger.info("Nacos 已连接（API 风格 %s，dataId=%s）", style, settings.NACOS_DATA_ID)
    if not raw.strip():
        logger.info("Nacos 上没有该 dataId 的配置，使用本地配置")
        return []

    try:
        overrides = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning("配置中心内容不是合法 JSON，已忽略: %s", e)
        return []

    applied = apply_overrides(overrides)
    logger.info("配置中心加载完成，生效 %d 项", len(applied))
    return applied
