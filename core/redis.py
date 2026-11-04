"""
Redis 客户端 - 共享会话存储

提供基于 Redis 的会话持久化，替代内存的 defaultdict。
支持多实例共享会话，是实现无状态化和 K8s 水平扩展的基础。
"""

import json
import uuid
from datetime import datetime
from typing import List, Optional, Dict, Any

from redis.asyncio import Redis as AsyncRedis

from core.config import settings
from models.schemas import Message


# 全局 Redis 连接池
_redis_pool: Optional[AsyncRedis] = None


async def get_redis() -> AsyncRedis:
    """获取 Redis 连接（单例连接池）"""
    global _redis_pool
    if _redis_pool is None:
        _redis_pool = AsyncRedis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            db=settings.REDIS_DB,
            password=settings.REDIS_PASSWORD or None,
            decode_responses=True,  # 自动解码为字符串
            protocol=2,  # 使用 RESP2 协议，兼容 Redis 3.x（RESP3 的 HELLO 命令需要 Redis 6+）
        )
    return _redis_pool


async def close_redis():
    """关闭 Redis 连接"""
    global _redis_pool
    if _redis_pool:
        await _redis_pool.close()
        _redis_pool = None


# ==================== 会话管理 ====================

def _messages_key(session_id: str) -> str:
    return f"session:{session_id}:messages"


def _meta_key(session_id: str) -> str:
    return f"session:{session_id}:meta"


async def create_session() -> str:
    """创建新会话，返回 session_id"""
    session_id = str(uuid.uuid4())
    redis = await get_redis()

    now = datetime.now().isoformat()
    # 使用显式 field/value 形式，兼容不同版本的 redis 客户端（mapping 形式在部分版本会报参数错误）
    await redis.hset(_meta_key(session_id), "created_at", now)
    await redis.hset(_meta_key(session_id), "updated_at", now)
    await redis.hset(_meta_key(session_id), "message_count", "0")
    await redis.expire(_meta_key(session_id), settings.REDIS_SESSION_TTL)
    await redis.expire(_messages_key(session_id), settings.REDIS_SESSION_TTL)

    return session_id


async def append_message(session_id: str, message: Message):
    """追加消息到会话"""
    redis = await get_redis()
    msg_key = _messages_key(session_id)
    meta_key = _meta_key(session_id)

    # 确保消息有 ID 和时间戳
    if not message.message_id:
        message.message_id = str(uuid.uuid4())
    if not message.timestamp:
        message.timestamp = datetime.now()

    # 序列化并追加到 List
    await redis.rpush(msg_key, message.model_dump_json())
    await redis.expire(msg_key, settings.REDIS_SESSION_TTL)

    # 更新元信息
    await redis.hset(meta_key, "updated_at", datetime.now().isoformat())
    await redis.hincrby(meta_key, "message_count", 1)
    await redis.expire(meta_key, settings.REDIS_SESSION_TTL)


async def get_messages(
    session_id: str,
    limit: Optional[int] = None,
    offset: int = 0,
) -> List[Message]:
    """获取会话历史消息"""
    redis = await get_redis()
    msg_key = _messages_key(session_id)

    if not await redis.exists(msg_key):
        return []

    if limit is not None:
        start = offset
        end = offset + limit - 1
        items = await redis.lrange(msg_key, start, end)
    else:
        items = await redis.lrange(msg_key, offset, -1)

    messages = []
    for item in items:
        try:
            data = json.loads(item)
            messages.append(Message(**data))
        except (json.JSONDecodeError, Exception):
            continue

    return messages


async def get_message_count(session_id: str) -> int:
    """获取会话消息数"""
    redis = await get_redis()
    meta_key = _meta_key(session_id)
    count = await redis.hget(meta_key, "message_count")
    return int(count) if count else 0


async def get_last_message_id(session_id: str) -> Optional[str]:
    """获取最后一条消息的 ID"""
    messages = await get_messages(session_id, limit=1, offset=0)
    # 注意：lrange 按索引，最后一条是 -1
    redis = await get_redis()
    msg_key = _messages_key(session_id)
    last = await redis.lindex(msg_key, -1)
    if last:
        try:
            data = json.loads(last)
            return data.get("message_id")
        except json.JSONDecodeError:
            pass
    return None


async def get_session_info(session_id: str) -> Optional[Dict[str, Any]]:
    """获取会话信息"""
    redis = await get_redis()
    meta_key = _meta_key(session_id)

    if not await redis.exists(meta_key):
        return None

    meta = await redis.hgetall(meta_key)
    return {
        "session_id": session_id,
        "created_at": meta.get("created_at", ""),
        "updated_at": meta.get("updated_at", ""),
        "message_count": int(meta.get("message_count", 0)),
    }


async def delete_session(session_id: str) -> bool:
    """删除会话"""
    redis = await get_redis()
    keys = [_messages_key(session_id), _meta_key(session_id)]
    deleted = await redis.delete(*keys)
    return deleted > 0


async def delete_message(session_id: str, message_id: str) -> bool:
    """删除指定消息"""
    redis = await get_redis()
    msg_key = _messages_key(session_id)

    # 遍历查找并删除
    messages = await redis.lrange(msg_key, 0, -1)
    for item in messages:
        try:
            data = json.loads(item)
            if data.get("message_id") == message_id:
                await redis.lrem(msg_key, 1, item)
                await redis.hincrby(_meta_key(session_id), "message_count", -1)
                return True
        except json.JSONDecodeError:
            continue
    return False


async def get_all_sessions(page: int = 1, page_size: int = 20) -> List[Dict[str, Any]]:
    """获取所有会话列表（扫描 Redis key）"""
    redis = await get_redis()
    pattern = "session:*:meta"
    cursor = 0
    all_sessions = []

    while True:
        cursor, keys = await redis.scan(cursor, match=pattern, count=100)
        for key in keys:
            meta = await redis.hgetall(key)
            session_id = key.replace("session:", "").replace(":meta", "")
            all_sessions.append({
                "session_id": session_id,
                "created_at": meta.get("created_at", ""),
                "updated_at": meta.get("updated_at", ""),
                "message_count": int(meta.get("message_count", 0)),
            })
        if cursor == 0:
            break

    all_sessions.sort(key=lambda x: x["updated_at"], reverse=True)

    start = (page - 1) * page_size
    end = start + page_size
    return all_sessions[start:end]


async def get_session_count() -> int:
    """获取会话总数"""
    redis = await get_redis()
    cursor = 0
    count = 0
    while True:
        cursor, keys = await redis.scan(cursor, match="session:*:meta", count=1000)
        count += len(keys)
        if cursor == 0:
            break
    return count