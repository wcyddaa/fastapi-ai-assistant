"""会话存储（Redis）——唯一的会话数据入口

设计说明（用大白话）：
- Redis 只存"活着的会话"，到期自动消失；不落库、不持久化，这是刻意的。
- 一个会话 = 一份 meta（谁、哪个班、什么时候）+ 一串消息；消息正文单独存，方便以后改一条（流式输出用得上）。
- 键名带租户，避免不同学校/班级串号。
- `open_session()` 是唯一的"开门"入口：校验会话存在 + 是不是你的，两个路由都调它，不再各写一遍。
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from redis.asyncio import Redis as AsyncRedis

from core.errors import AppError
from core.config import settings
from models.schemas import Message

logger = logging.getLogger(__name__)

_redis: Optional[AsyncRedis] = None


async def get_redis() -> AsyncRedis:
    global _redis
    if _redis is None:
        _redis = AsyncRedis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            db=settings.REDIS_DB,
            password=settings.REDIS_PASSWORD or None,
            decode_responses=True,
            protocol=2,  # Redis 3.x 兼容
        )
    return _redis


async def close_redis() -> None:
    global _redis
    if _redis:
        await _redis.aclose()
        _redis = None


async def ping() -> bool:
    try:
        return bool(await (await get_redis()).ping())
    except Exception:  # noqa: BLE001 - 探针不抛异常
        return False


# ==================== 键 ====================

def _meta(tenant_id: int, sid: str) -> str:
    return f"sess:{tenant_id}:{sid}:meta"


def _list(tenant_id: int, sid: str) -> str:
    return f"sess:{tenant_id}:{sid}:msgs"


def _msg(tenant_id: int, sid: str, mid: str) -> str:
    return f"msg:{tenant_id}:{sid}:{mid}"


def _index(tenant_id: int) -> str:
    return f"tenant:{tenant_id}:sessions"


@dataclass(frozen=True)
class SessionMeta:
    tenant_id: int
    session_id: str
    class_id: Optional[int]
    owner_id: str
    created_at: str
    updated_at: str
    message_count: int


# ==================== 会话 ====================

async def create_session(
    tenant_id: int,
    class_id: Optional[int] = None,
    owner_id: Optional[str] = None,
) -> str:
    sid = str(uuid.uuid4())
    redis = await get_redis()
    now = datetime.now().isoformat()
    await redis.hset(_meta(tenant_id, sid), mapping={
        "tenant_id": str(tenant_id),
        "session_id": sid,
        "class_id": "" if class_id is None else str(class_id),
        "owner_id": (owner_id or "").strip(),
        "created_at": now,
        "updated_at": now,
        "message_count": "0",
    })
    await redis.expire(_meta(tenant_id, sid), settings.REDIS_SESSION_TTL)
    await redis.zadd(_index(tenant_id), {sid: datetime.now().timestamp()})
    await redis.expire(_index(tenant_id), settings.REDIS_SESSION_TTL)
    return sid


async def get_session_meta(tenant_id: int, sid: str) -> Optional[SessionMeta]:
    raw = await (await get_redis()).hgetall(_meta(tenant_id, sid))
    if not raw:
        return None
    class_id = raw.get("class_id") or ""
    return SessionMeta(
        tenant_id=int(raw.get("tenant_id") or tenant_id),
        session_id=raw.get("session_id") or sid,
        class_id=int(class_id) if class_id else None,
        owner_id=raw.get("owner_id") or "",
        created_at=raw.get("created_at") or "",
        updated_at=raw.get("updated_at") or "",
        message_count=int(raw.get("message_count") or 0),
    )


async def open_session(
    tenant_id: int,
    sid: str,
    *,
    owner_id: str = "",
    is_admin: bool = False,
    action: str = "read",
) -> SessionMeta:
    """唯一的会话开门入口：不存在 / 不是你的 / 不是管理员 => 404（不暴露存在性）"""
    meta = await get_session_meta(tenant_id, sid)
    if meta is None:
        raise AppError("SESSION_NOT_FOUND", "会话不存在", 404)

    if is_admin:
        return meta

    owner_id = (owner_id or "").strip()
    if owner_id and meta.owner_id and owner_id == meta.owner_id:
        return meta

    logger.info("session denied action=%s sid=%s", action, sid[:8])
    raise AppError("SESSION_NOT_FOUND", "会话不存在", 404)


# ==================== 消息 ====================

async def append_message(tenant_id: int, sid: str, message: Message) -> str:
    """追加一条消息；超过 MAX_HISTORY_LENGTH 自动裁掉最旧的（Redis 里不无限涨）"""
    redis = await get_redis()
    message.message_id = message.message_id or str(uuid.uuid4())
    message.timestamp = message.timestamp or datetime.now()

    await redis.hset(_msg(tenant_id, sid, message.message_id), mapping={
        "role": message.role,
        "content": message.content,
        "timestamp": message.timestamp.isoformat(),
        "message_id": message.message_id,
    })
    await redis.expire(_msg(tenant_id, sid, message.message_id), settings.REDIS_SESSION_TTL)

    await redis.rpush(_list(tenant_id, sid), message.message_id)
    await redis.expire(_list(tenant_id, sid), settings.REDIS_SESSION_TTL)
    await _trim(tenant_id, sid, max(int(settings.MAX_HISTORY_LENGTH), 2))

    now = datetime.now()
    await redis.hset(_meta(tenant_id, sid), mapping={"updated_at": now.isoformat()})
    await redis.hincrby(_meta(tenant_id, sid), "message_count", 1)
    await redis.expire(_meta(tenant_id, sid), settings.REDIS_SESSION_TTL)
    await redis.zadd(_index(tenant_id), {sid: now.timestamp()})
    return message.message_id


async def _trim(tenant_id: int, sid: str, keep: int) -> None:
    redis = await get_redis()
    key = _list(tenant_id, sid)
    total = await redis.llen(key)
    if total <= keep:
        return
    stale = await redis.lrange(key, 0, total - keep - 1)
    await redis.ltrim(key, -keep, -1)
    if stale:
        await redis.delete(*[_msg(tenant_id, sid, mid) for mid in stale])


async def get_messages(
    tenant_id: int,
    sid: str,
    limit: Optional[int] = None,
    offset: int = 0,
) -> List[Message]:
    redis = await get_redis()
    ids = await (redis.lrange(_list(tenant_id, sid), offset, offset + limit - 1) if limit
                 else redis.lrange(_list(tenant_id, sid), offset, -1))
    if not ids:
        return []

    pipe = redis.pipeline()
    for mid in ids:
        pipe.hgetall(_msg(tenant_id, sid, mid))
    rows = await pipe.execute()

    result: List[Message] = []
    for row in rows:
        if not row:
            continue
        try:
            result.append(Message(
                role=row.get("role", "user"),
                content=row.get("content", ""),
                timestamp=datetime.fromisoformat(row["timestamp"]) if row.get("timestamp") else datetime.now(),
                message_id=row.get("message_id"),
            ))
        except Exception:  # noqa: BLE001 - 单条坏数据不影响整段历史
            logger.warning("skip bad message sid=%s", sid[:8])
    return result


async def get_message_count(tenant_id: int, sid: str) -> int:
    count = await (await get_redis()).hget(_meta(tenant_id, sid), "message_count")
    return int(count) if count else 0


async def get_last_message_id(tenant_id: int, sid: str) -> Optional[str]:
    return await (await get_redis()).lindex(_list(tenant_id, sid), -1)


async def get_session_info(tenant_id: int, sid: str) -> Optional[Dict[str, Any]]:
    meta = await get_session_meta(tenant_id, sid)
    if meta is None:
        return None
    return {
        "session_id": meta.session_id,
        "created_at": meta.created_at,
        "updated_at": meta.updated_at,
        "message_count": meta.message_count,
    }


async def delete_session(tenant_id: int, sid: str) -> bool:
    redis = await get_redis()
    if await get_session_meta(tenant_id, sid) is None:
        return False
    ids = await redis.lrange(_list(tenant_id, sid), 0, -1)
    await redis.delete(_meta(tenant_id, sid), _list(tenant_id, sid),
                       *[_msg(tenant_id, sid, mid) for mid in ids])
    await redis.zrem(_index(tenant_id), sid)
    return True


async def delete_message(tenant_id: int, sid: str, message_id: str) -> bool:
    redis = await get_redis()
    if not await redis.lrem(_list(tenant_id, sid), 1, message_id):
        return False
    await redis.delete(_msg(tenant_id, sid, message_id))
    await redis.hincrby(_meta(tenant_id, sid), "message_count", -1)
    return True


async def list_sessions(
    tenant_id: int,
    page: int = 1,
    page_size: int = 20,
    class_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """会话列表（管理用）：ZSET 按更新时间倒序，最多扫 500 条"""
    redis = await get_redis()
    ids = await redis.zrevrange(_index(tenant_id), 0, 499)
    rows: List[Dict[str, Any]] = []
    for sid in ids:
        meta = await get_session_meta(tenant_id, sid)
        if meta is None or (class_id is not None and meta.class_id != class_id):
            continue
        rows.append({
            "session_id": meta.session_id,
            "created_at": meta.created_at,
            "updated_at": meta.updated_at,
            "message_count": meta.message_count,
        })
    rows.sort(key=lambda r: r["updated_at"], reverse=True)
    start = (page - 1) * page_size
    return rows[start:start + page_size]


async def count_sessions(tenant_id: int, class_id: Optional[int] = None) -> int:
    if class_id is None:
        return int(await (await get_redis()).zcard(_index(tenant_id)))
    return len(await list_sessions(tenant_id, page=1, page_size=500, class_id=class_id))
