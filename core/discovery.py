"""服务发现（Nacos）——服务间调用不再写死 localhost

两个方向：
1. **注册自己**：把本服务以 `ai-assistant` 注册到 Nacos（临时实例 + 5 秒心跳），Java 侧就能用
   `http://ai-assistant` 调用，而不是 `http://localhost:8000`。
2. **发现别人**：启动时与后台定时从 Nacos 拉取 `xs-*` 的实例地址，`service_url()`
   在调用处同步取缓存；Nacos 不可达时回退到配置里的兜底地址并打警告。

Nacos 3.x 的客户端 API（无需 SDK）：
  GET /nacos/v3/client/ns/instance/list?namespaceId=public&groupName=G&serviceName=NAME
注册/心跳：
  POST /nacos/v3/client/ns/instance      (ephemeral=true)
  PUT  /nacos/v3/client/ns/instance/beat
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
from typing import Dict, Optional

import httpx

from core.config import settings

logger = logging.getLogger(__name__)

SELF_SERVICE = "ai-assistant"
# 需要发现的 Java 服务 -> 配置里的兜底地址字段
DISCOVERED: Dict[str, str] = {
    "xs-auth": "XS_AUTH_BASE_URL",
    "xs-user": "XS_USER_BASE_URL",
    "xs-course": "XS_COURSE_BASE_URL",
    "xs-book": "XS_DATA_BASE_URL",
    "xs-exam": "XS_EXAM_BASE_URL",
    "xs-config": "XS_CONFIG_BASE_URL",
    "xs-learning": "XS_LEARNING_BASE_URL",
    "xs-data": "XS_DATASVC_BASE_URL",
    "xs-notification": "XS_NOTIFICATION_BASE_URL",
}

_cache: Dict[str, str] = {}          # service -> http://ip:port
_cache_at: Dict[str, float] = {}
_beat_task: Optional[asyncio.Task] = None
_refresh_task: Optional[asyncio.Task] = None
_registered = False

_TTL_SECONDS = 15


def _nacos_base() -> str:
    server = (settings.NACOS_SERVER or "").strip().rstrip("/")
    if not server:
        return ""
    return server if server.startswith(("http://", "https://")) else f"http://{server}"


def _namespace() -> str:
    return settings.NACOS_NAMESPACE or "public"


def _auth_params() -> Dict[str, str]:
    return {"accessToken": settings.NACOS_ACCESS_TOKEN} if getattr(settings, "NACOS_ACCESS_TOKEN", "") else {}


def _local_ip() -> str:
    """取本机对外 IP（Nacos 列表里也是这个地址）"""
    ip = getattr(settings, "SERVICE_IP", "") or ""
    if ip:
        return ip
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:  # noqa: BLE001
        return "127.0.0.1"


def service_url(name: str) -> str:
    """调用处使用：优先返回 Nacos 里当前实例地址，其次回退配置兜底"""
    cached = _cache.get(name)
    if cached and time.monotonic() - _cache_at.get(name, 0) < _TTL_SECONDS * 4:
        return cached

    field = DISCOVERED.get(name)
    fallback = getattr(settings, field, "") if field else ""
    if fallback:
        logger.warning("服务 %s 未从 Nacos 解析到实例，降级使用 %s", name, fallback)
        return fallback
    raise RuntimeError(f"服务 {name} 无可用实例，且未配置兜底地址")


async def refresh_once(client: httpx.AsyncClient) -> None:
    base = _nacos_base()
    if not base:
        return
    for name in DISCOVERED:
        try:
            resp = await client.get(
                f"{base}/nacos/v3/client/ns/instance/list",
                params={"namespaceId": _namespace(), "groupName": settings.NACOS_GROUP,
                        "serviceName": name, **_auth_params()},
            )
            if resp.status_code != 200:
                continue
            data = (resp.json() or {}).get("data") or []
            healthy = [i for i in data if i.get("healthy", True)]
            if healthy:
                inst = healthy[0]
                _cache[name] = f"http://{inst['ip']}:{inst['port']}"
                _cache_at[name] = time.monotonic()
        except httpx.HTTPError as e:
            logger.debug("发现 %s 失败: %s", name, e)


async def _refresh_loop() -> None:
    async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
        while True:
            await refresh_once(client)
            await asyncio.sleep(_TTL_SECONDS)


async def _keepalive_loop(port: int) -> None:
    """Nacos 3.x 的 HTTP 接口没有心跳端点（beat 返回 501），
    临时实例只能靠**周期性重新注册**维持：每次 POST 会刷新该实例的存活时间。"""
    base = _nacos_base()
    if not base:
        return
    ip = _local_ip()
    async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
        while True:
            try:
                await client.post(
                    f"{base}/nacos/v3/client/ns/instance",
                    params={"namespaceId": _namespace(), "groupName": settings.NACOS_GROUP,
                            "serviceName": SELF_SERVICE, "ip": ip, "port": port,
                            "weight": 1, "enabled": True, "healthy": True, "ephemeral": True,
                            **_auth_params()},
                )
            except httpx.HTTPError as e:
                logger.debug("重新注册失败: %s", e)
            await asyncio.sleep(10)


async def start(port: int) -> None:
    """注册自己 + 启动发现/心跳后台任务（Nacos 未配置则跳过）"""
    global _beat_task, _refresh_task, _registered
    base = _nacos_base()
    if not base:
        logger.info("未配置 NACOS_SERVER，服务发现与自注册跳过")
        return

    ip = _local_ip()
    try:
        async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
            resp = await client.post(
                f"{base}/nacos/v3/client/ns/instance",
                params={"namespaceId": _namespace(), "groupName": settings.NACOS_GROUP,
                        "serviceName": SELF_SERVICE, "ip": ip, "port": port,
                        "weight": 1, "enabled": True, "healthy": True, "ephemeral": True,
                        **_auth_params()},
            )
            _registered = resp.status_code == 200
            logger.info("向 Nacos 注册 %s -> %s:%s：%s", SELF_SERVICE, ip, port,
                        "成功" if _registered else f"失败({resp.status_code})")
            await refresh_once(client)
    except httpx.HTTPError as e:
        logger.warning("连接 Nacos 失败，服务发现不可用: %s", e)

    _beat_task = asyncio.create_task(_keepalive_loop(port))
    _refresh_task = asyncio.create_task(_refresh_loop())


async def stop() -> None:
    global _beat_task, _refresh_task, _registered
    for task in (_beat_task, _refresh_task):
        if task:
            task.cancel()
    _beat_task = _refresh_task = None
    if _registered and _nacos_base():
        try:
            async with httpx.AsyncClient(timeout=2.0, trust_env=False) as client:
                await client.delete(
                    f"{_nacos_base()}/nacos/v3/client/ns/instance",
                    params={"namespaceId": _namespace(), "groupName": settings.NACOS_GROUP,
                            "serviceName": SELF_SERVICE, "ip": _local_ip(), "port": int(os.getenv("PORT", "8000")),
                            "ephemeral": True, **_auth_params()},
                )
        except httpx.HTTPError:
            pass
        _registered = False
