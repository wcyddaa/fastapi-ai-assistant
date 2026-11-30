"""
xs-learning 学习服务客户端 - 记录学生提问
"""
import logging
import httpx
from core.config import settings
from core.discovery import service_url

logger = logging.getLogger(__name__)


async def log_student_question(
    class_id: int,
    student_id: int,
    student_name: str,
    question: str,
    answer: str,
    topics: str = "",
    tokens_used: int = 0,
) -> bool:
    """
    记录学生提问到 xs-learning 服务

    Args:
        class_id: 教学班ID
        student_id: 学生ID
        student_name: 学生姓名
        question: 提问内容
        answer: AI回答内容
        topics: 提问主题标签
        tokens_used: 消耗Token数

    Returns:
        是否记录成功
    """
    url = f"{service_url('xs-learning')}/api/question-log"
    payload = {
        "classId": class_id,
        "studentId": student_id,
        "studentName": student_name,
        "question": question,
        "answer": answer,
        "topics": topics,
        "tokensUsed": tokens_used,
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            body = resp.json()
        if body.get("code") == 200:
            return True
        logger.warning(f"记录提问失败: {body.get('message')}")
        return False
    except Exception as e:
        logger.warning(f"记录提问异常: {e}")
        return False