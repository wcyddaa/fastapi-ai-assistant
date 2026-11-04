"""
用户对话存储 - Redis 最近20条 + MySQL 永久存储

Redis: 每个用户保留最近20条对话，用于提问分析智能体快速分析
MySQL: 通过 xs-learning 服务永久存储所有对话记录
"""
import json
import logging
from datetime import datetime
from typing import Optional

from core import redis as redis_store
from core.config import settings

logger = logging.getLogger(__name__)

# Redis key 前缀
USER_CONV_PREFIX = "user:conv"
MAX_RECENT_CONV = 20


async def save_user_conversation(
    user_id: int,
    role: str,
    content: str,
    class_id: int = 0,
    student_name: str = "",
    topics: str = "",
    tokens_used: int = 0,
) -> bool:
    """
    保存用户对话到 Redis（最近20条）+ MySQL（永久）

    Args:
        user_id: 用户ID
        role: 角色 (user/assistant)
        content: 对话内容
        class_id: 教学班ID
        student_name: 学生姓名
        topics: 主题标签
        tokens_used: Token消耗

    Returns:
        是否保存成功
    """
    conv = {
        "user_id": user_id,
        "role": role,
        "content": content,
        "class_id": class_id,
        "student_name": student_name,
        "topics": topics,
        "tokens_used": tokens_used,
        "timestamp": datetime.now().isoformat(),
    }

    # 1. 保存到 Redis（最近20条）
    try:
        redis = await redis_store.get_redis()
        key = f"{USER_CONV_PREFIX}:{user_id}"
        await redis.rpush(key, json.dumps(conv, ensure_ascii=False))
        # 保持只保留最近20条
        await redis.ltrim(key, -MAX_RECENT_CONV, -1)
        # 设置过期时间 30 天
        await redis.expire(key, 30 * 86400)
    except Exception as e:
        logger.warning(f"Redis 保存对话失败: user_id={user_id}, error={e}")

    # 2. 保存到 MySQL（通过 xs-learning）
    if role == "user":
        try:
            from core.learning_client import log_student_question
            await log_student_question(
                class_id=class_id,
                student_id=user_id,
                student_name=student_name,
                question=content,
                answer="",
                topics=topics,
                tokens_used=tokens_used,
            )
        except Exception as e:
            logger.warning(f"MySQL 保存对话失败: user_id={user_id}, error={e}")

    return True


async def update_conversation_answer(
    user_id: int,
    question: str,
    answer: str,
    class_id: int = 0,
    student_name: str = "",
    topics: str = "",
    tokens_used: int = 0,
):
    """更新对话的 AI 回答（用户提问后，AI 回答时调用）"""
    # 更新 Redis 中最近一条 assistant 消息
    try:
        redis = await redis_store.get_redis()
        key = f"{USER_CONV_PREFIX}:{user_id}"
        # 追加 assistant 回答
        conv = {
            "user_id": user_id,
            "role": "assistant",
            "content": answer,
            "class_id": class_id,
            "student_name": student_name,
            "topics": topics,
            "tokens_used": tokens_used,
            "timestamp": datetime.now().isoformat(),
        }
        await redis.rpush(key, json.dumps(conv, ensure_ascii=False))
        await redis.ltrim(key, -MAX_RECENT_CONV, -1)
        await redis.expire(key, 30 * 86400)
    except Exception as e:
        logger.warning(f"Redis 更新回答失败: user_id={user_id}, error={e}")

    # 更新 MySQL 中的回答
    try:
        from core.learning_client import log_student_question
        await log_student_question(
            class_id=class_id,
            student_id=user_id,
            student_name=student_name,
            question=question,
            answer=answer,
            topics=topics,
            tokens_used=tokens_used,
        )
    except Exception as e:
        logger.warning(f"MySQL 更新回答失败: user_id={user_id}, error={e}")


async def get_recent_conversations(user_id: int, limit: int = MAX_RECENT_CONV) -> list[dict]:
    """
    获取用户最近 N 条对话（从 Redis）

    Args:
        user_id: 用户ID
        limit: 获取条数，默认20

    Returns:
        对话列表，按时间升序
    """
    try:
        redis = await redis_store.get_redis()
        key = f"{USER_CONV_PREFIX}:{user_id}"
        items = await redis.lrange(key, -limit, -1)
        conversations = []
        for item in items:
            try:
                conversations.append(json.loads(item))
            except json.JSONDecodeError:
                continue
        return conversations
    except Exception as e:
        logger.warning(f"Redis 获取对话失败: user_id={user_id}, error={e}")
        return []


async def get_conversation_count(user_id: int) -> int:
    """获取用户 Redis 中对话数量"""
    try:
        redis = await redis_store.get_redis()
        key = f"{USER_CONV_PREFIX}:{user_id}"
        return await redis.llen(key)
    except Exception:
        return 0


async def clear_user_conversations(user_id: int):
    """清除用户 Redis 中的对话缓存"""
    try:
        redis = await redis_store.get_redis()
        key = f"{USER_CONV_PREFIX}:{user_id}"
        await redis.delete(key)
    except Exception as e:
        logger.warning(f"Redis 清除对话失败: user_id={user_id}, error={e}")