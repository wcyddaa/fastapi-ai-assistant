"""
教学班运行上下文聚合

问答 / 作业智能体在回答前需要知道「自己在哪个教学班、班里有什么」，
这里统一从 xs-course、xs-book 拉取教学班事实，供提示词注入使用。

只做只读查询与轻量缓存，任何子服务失败都不会阻断对话，只会降级为缺失字段。
"""

import logging
import time
from typing import Any, Dict, List, Optional

import httpx

from core.config import settings

logger = logging.getLogger(__name__)

# 教学班上下文缓存：教学班信息变化不频繁，短缓存可减少每次提问的下游请求
_CACHE_TTL = 60  # 秒
_profile_cache: Dict[int, tuple[float, Dict[str, Any]]] = {}


def _api_get(url: str, params: Optional[dict] = None, timeout: float = 10.0) -> Optional[dict]:
    """同步式 GET，返回 ApiResponse.data；失败返回 None（不抛异常）"""
    try:
        # trust_env=False：避免本机代理把 localhost 请求转发出去
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            body = resp.json()
        if body.get("code") != 200:
            logger.warning(f"[class_context] {url} 返回 code={body.get('code')} msg={body.get('message')}")
            return None
        return body.get("data")
    except Exception as e:
        logger.warning(f"[class_context] 请求失败 {url}: {type(e).__name__}: {e}")
        return None


def _fetch_class_info(class_id: int) -> Dict[str, Any]:
    data = _api_get(f"{settings.XS_COURSE_BASE_URL}/api/classes/{class_id}")
    return data or {}


def _fetch_class_students(class_id: int) -> List[Dict[str, Any]]:
    data = _api_get(f"{settings.XS_COURSE_BASE_URL}/api/classes/{class_id}/students")
    return data or []


def _fetch_class_courses(class_id: int) -> List[Dict[str, Any]]:
    data = _api_get(f"{settings.XS_COURSE_BASE_URL}/api/classes/{class_id}/courses")
    return data or []


def _fetch_class_textbooks(class_id: int) -> List[Dict[str, Any]]:
    """教学班绑定的教材（多对多绑定，只取解析完成的教材）"""
    data = _api_get(
        f"{settings.XS_DATA_BASE_URL}/api/textbooks",
        params={"classId": class_id, "page": 1, "size": 100},
        timeout=15.0,
    )
    if not data:
        return []
    rows = data.get("list") if isinstance(data, dict) else data
    textbooks = []
    for tb in rows or []:
        if not tb.get("id"):
            continue
        status = str(tb.get("processStatus") or "")
        if status and status != "completed":
            continue
        textbooks.append({
            "id": tb["id"],
            "title": tb.get("title") or "未命名教材",
            "totalPages": tb.get("totalPages") or 0,
            "fileType": tb.get("fileType") or "",
        })
    return textbooks


def _fetch_textbook_outline(textbook_id: str) -> List[str]:
    """教材目录摘要（解析目录页得到的章节标题），失败返回空列表"""
    data = _api_get(f"{settings.XS_DATA_BASE_URL}/api/textbooks/{textbook_id}/outline", timeout=15.0)
    if not data:
        return []
    return [c for c in (data.get("chapters") or []) if c]


def get_class_profile(class_id: int) -> Dict[str, Any]:
    """
    获取教学班完整上下文（带 60 秒缓存）

    Returns:
        {
          "classId", "className", "description", "college", "status",
          "teacherNames", "studentCount", "students": [{"id","name"}],
          "courses": [{"id","name"}], "textbooks": [{"id","title","totalPages"}]
        }
    """
    now = time.time()
    cached = _profile_cache.get(class_id)
    if cached and now - cached[0] < _CACHE_TTL:
        return cached[1]

    info = _fetch_class_info(class_id)
    students = _fetch_class_students(class_id)
    courses = _fetch_class_courses(class_id)
    textbooks = _fetch_class_textbooks(class_id)
    # 附带目录摘要，让智能体在对话开始时就了解教材大致内容
    for tb in textbooks:
        tb["chapters"] = _fetch_textbook_outline(tb["id"])

    profile = {
        "classId": class_id,
        "className": info.get("name") or f"教学班 {class_id}",
        "description": info.get("description") or "",
        "college": info.get("college") or "",
        "status": info.get("status") or "",
        "teacherNames": info.get("teacherNames") or info.get("teacherName") or "",
        "studentCount": info.get("studentCount")
        if info.get("studentCount") is not None else len(students),
        "students": [
            {
                "id": s.get("studentId"),
                "name": s.get("studentName") or "",
                "account": s.get("studentAccount") or "",
            }
            for s in students
        ],
        "courses": [{"id": c.get("id"), "name": c.get("name") or ""} for c in courses if c.get("id")],
        "textbooks": textbooks,
    }
    _profile_cache[class_id] = (now, profile)
    logger.info(
        f"[class_context] 教学班 {class_id} 上下文: "
        f"name={profile['className']}, 学生={profile['studentCount']}, "
        f"教材={len(textbooks)}, 课程={len(profile['courses'])}"
    )
    return profile


def invalidate_class_profile(class_id: Optional[int] = None) -> None:
    """清除教学班上下文缓存（教学班增减学生/教材后可调用）"""
    if class_id is None:
        _profile_cache.clear()
    else:
        _profile_cache.pop(class_id, None)
