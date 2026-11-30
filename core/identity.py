"""身份核验：以 xs-auth 为唯一身份源

为什么不在本地验签：xs-auth 的 RSA 密钥对是**启动时随机生成**的（`SecurityConfig.keyPair()`
里 `SecureUtil.rsa()`），既没有 JWKS 也没有导出公钥，本地无法验签。所以这里采用
「令牌自省」（introspection）：拿 token 调 `/auth/me`，由 xs-auth 判定真伪，结果缓存 60 秒。

代价：每次登录态换一次 RPC（缓存后 1 分钟内免费），换来的是"身份只有一个来源"，
不会出现两边各算一套、谁也说不清谁对的情况。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import httpx

from core.errors import AppError
from core.config import settings
from core.discovery import service_url

_TTL_SECONDS = 60
_cache: Dict[str, Tuple["Identity", float]] = {}


@dataclass(frozen=True)
class Identity:
    user_id: int
    role_id: int
    name: str


def _cache_key(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]


def _normalize(authorization: Optional[str]) -> str:
    token = (authorization or "").strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    return token


async def verify_token(authorization: Optional[str]) -> Identity:
    """校验令牌；失败抛 401，身份服务不可达抛 503（两者语义不同，不能混）"""
    token = _normalize(authorization)
    if not token:
        raise AppError("UNAUTHORIZED", "请先登录", 401)

    key = _cache_key(token)
    hit = _cache.get(key)
    if hit and hit[1] > time.monotonic():
        return hit[0]

    url = f"{service_url('xs-auth').rstrip('/')}/auth/me"
    try:
        async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
            resp = await client.get(url, headers={"Authorization": token})
    except httpx.HTTPError as e:
        raise AppError("AUTH_UNAVAILABLE", "身份服务暂不可用，请稍后重试", 503, cause=e) from e

    if resp.status_code in (401, 403):
        raise AppError("UNAUTHORIZED", "登录已过期，请重新登录", 401)
    if resp.status_code != 200:
        raise AppError("AUTH_UNAVAILABLE", "身份服务暂不可用，请稍后重试", 503)

    data = (resp.json() or {}).get("data") or {}
    user_id = int(data.get("userId") or 0)
    if not user_id:
        raise AppError("UNAUTHORIZED", "登录已过期，请重新登录", 401)

    identity = Identity(
        user_id=user_id,
        role_id=int(data.get("roleId") or 0),
        name=str(data.get("name") or data.get("username") or ""),
    )
    _cache[key] = (identity, time.monotonic() + _TTL_SECONDS)
    return identity


def clear_cache() -> None:
    _cache.clear()
