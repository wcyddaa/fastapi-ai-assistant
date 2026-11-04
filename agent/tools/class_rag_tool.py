"""
班级隔离 RAG 检索工具 - 按教学班限定知识库搜索范围

通过 class_id 获取班级关联课程的教材、教学班绑定教材和课件，只搜索本班范围内的资源。
工具在构造时就把 class_id 固定在闭包里，LLM 无法通过参数切换到其它教学班。
"""
import logging
import httpx
from typing import Optional
from langchain.tools import tool
from core.config import settings

logger = logging.getLogger(__name__)


async def _get_class_courses(class_id: int) -> list[dict]:
    """获取教学班关联的全部课程"""
    url = f"{settings.XS_COURSE_BASE_URL}/api/classes/{class_id}/courses"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            body = resp.json()
        logger.info(f"[class_rag] GET {url} -> HTTP {resp.status_code}, body.code={body.get('code')}")
        if body.get("code") != 200:
            logger.warning(f"[class_rag] xs-course 返回非200: {body}")
            return []
        courses = body.get("data") or []
        logger.info(f"[class_rag] 教学班 {class_id} 关联 {len(courses)} 门课程")
        return courses
    except httpx.RequestError as e:
        logger.error(f"[class_rag] 请求 xs-course 失败: {url}, 错误: {e}")
        return []
    except Exception as e:
        logger.error(f"[class_rag] 获取课程列表异常: {url}, 错误: {type(e).__name__}: {e}")
        return []


async def _get_class_bound_textbooks(class_id: int) -> list[dict]:
    """获取管理员教材库中绑定到该教学班的教材"""
    url = f"{settings.XS_DATA_BASE_URL}/api/textbooks"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params={"classId": class_id, "page": 1, "size": 100})
            resp.raise_for_status()
            body = resp.json()
        if body.get("code") != 200:
            logger.warning(f"[class_rag] xs-book 教材列表返回非200: {body.get('message')}")
            return []
        data = body.get("data") or {}
        rows = data.get("list") if isinstance(data, dict) else data
        textbooks = []
        for tb in rows or []:
            tid = tb.get("id")
            if tid:
                textbooks.append({
                    "textbookId": tid,
                    "textbookTitle": tb.get("title", ""),
                    "courseId": None,
                    "courseName": "",
                })
        return textbooks
    except Exception as e:
        logger.error(f"[class_rag] 获取教学班绑定教材失败: {type(e).__name__}: {e}")
        return []


async def _get_class_textbooks(class_id: int) -> list[dict]:
    """获取教学班可用教材：课程关联教材 + 管理员绑定到本班的教材"""
    courses, bound = await _get_class_courses(class_id), await _get_class_bound_textbooks(class_id)
    textbooks = []
    seen = set()
    for course in courses:
        tid = course.get("textbookId")
        if tid and tid not in seen:
            seen.add(tid)
            textbooks.append({
                "textbookId": tid,
                "textbookTitle": course.get("textbookTitle", ""),
                "courseId": course.get("id"),
                "courseName": course.get("name", ""),
            })
    for tb in bound:
        tid = tb["textbookId"]
        if tid not in seen:
            seen.add(tid)
            textbooks.append(tb)
    logger.info(f"[class_rag] 教学班 {class_id} 可用教材 {len(textbooks)} 本")
    return textbooks


async def _search_knowledge(
    class_id: int,
    query: str,
    top_k: int = 5,
    min_score: Optional[float] = None,
) -> str:
    textbooks = await _get_class_textbooks(class_id)
    if not textbooks:
        return "该教学班暂无关联教材。"

    textbook_ids = [t["textbookId"] for t in textbooks]
    logger.info(f"[class_rag] 开始搜索教材知识库: class_id={class_id}, query='{query}', textbooks={textbook_ids}")

    url = f"{settings.XS_DATA_BASE_URL}/api/textbooks/search"
    all_results = []

    for tid in textbook_ids:
        payload = {
            "query": query,
            "topK": top_k,
            "textbookId": tid,
        }
        if min_score is not None:
            payload["minScore"] = min_score

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                body = resp.json()
            if body.get("code") == 200:
                results = body.get("data", [])
                for r in results:
                    r["_textbookId"] = tid
                all_results.extend(results)
        except Exception as e:
            logger.error(f"[class_rag] 搜索教材 {tid} 异常: {type(e).__name__}: {e}")

    if not all_results:
        return f"在本教学班关联的教材中未找到与「{query}」相关的内容。"

    all_results.sort(key=lambda r: r.get("score", 0.0), reverse=True)
    all_results = all_results[:top_k]

    lines = [f"在本教学班教材中找到 {len(all_results)} 条相关结果：\n"]
    for i, r in enumerate(all_results, 1):
        title = r.get("textbookTitle", "未知教材")
        start_page = r.get("startPage", "?")
        end_page = r.get("endPage", "?")
        content = r.get("content", "")
        score = r.get("score", 0.0)

        page_info = f"第{start_page}页"
        if start_page != end_page:
            page_info += f"-{end_page}页"

        lines.append(
            f"--- 结果 {i}（{page_info}）---\n"
            f"教材：{title}\n"
            f"相似度：{score:.4f}\n"
            f"内容：{content}\n"
        )

    return "\n".join(lines)


async def _search_courseware(class_id: int, query: str, top_k: int = 5) -> str:
    courses = await _get_class_courses(class_id)
    if not courses:
        return "该教学班暂无关联课程。"

    course_ids = [c.get("id") for c in courses if c.get("id") is not None]

    url = f"{settings.XS_DATA_BASE_URL}/api/courseware/search"
    all_results = []

    for cid in course_ids:
        payload = {
            "query": query,
            "topK": top_k,
            "textbookId": str(cid),
        }
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                body = resp.json()
            if body.get("code") == 200:
                all_results.extend(body.get("data", []))
        except Exception:
            continue

    if not all_results:
        return "在本教学班关联的课件中未找到相关内容。"

    all_results.sort(key=lambda r: r.get("score", 0.0), reverse=True)
    all_results = all_results[:top_k]

    lines = [f"在本教学班课件中找到 {len(all_results)} 条相关结果：\n"]
    for i, r in enumerate(all_results, 1):
        title = r.get("textbookTitle", "未知课件")
        page = r.get("startPage", "?")
        content = r.get("content", "")
        score = r.get("score", 0.0)
        lines.append(
            f"--- 课件结果 {i}（第{page}页）---\n"
            f"课件：{title}\n"
            f"相似度：{score:.4f}\n"
            f"内容：{content}\n"
        )

    return "\n".join(lines)


def make_class_rag_tools(class_id: int) -> list:
    """构造绑定指定教学班的 RAG 工具（class_id 由服务端固定，模型无法更改）"""

    @tool
    async def search_class_knowledge(query: str, top_k: int = 5, min_score: Optional[float] = None) -> str:
        """搜索本教学班关联的教材知识库（仅限本班教材范围）。

        Args:
            query: 搜索关键词或问题描述
            top_k: 返回最相关的前 K 条结果，默认 5
            min_score: 可选，最低相似度分数阈值（0~1）
        """
        return await _search_knowledge(class_id, query, top_k, min_score)

    @tool
    async def search_class_courseware(query: str, top_k: int = 5) -> str:
        """搜索本教学班关联课程的课件内容（仅限本班课程范围）。

        Args:
            query: 搜索关键词或问题描述
            top_k: 返回最相关的前 K 条结果，默认 5
        """
        return await _search_courseware(class_id, query, top_k)

    return [search_class_knowledge, search_class_courseware]
