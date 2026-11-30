"""
班级隔离 RAG 检索工具 - 按教学班限定知识库搜索范围

通过 class_id 获取教学班绑定的教材与关联课程，只搜索本班范围内的资源。
工具在构造时就把 class_id 固定在闭包里，LLM 无法通过参数切换到其它教学班。

对外提供两类能力：
- retrieve_class_knowledge / retrieve_class_courseware：结构化检索结果，
  供对话服务在「调用模型之前」先行注入，保证一定有教材依据（RAG-first）。
- make_class_rag_tools：绑定教学班的工具集，供模型在追问时自行补检索。
"""
import asyncio
import logging
from typing import Any, Dict, List, Optional

import httpx
from langchain.tools import tool

from core.config import settings
from core.discovery import service_url

logger = logging.getLogger(__name__)


class RetrievalError(RuntimeError):
    """检索服务异常（区别于"确实没有命中"）——上层据此返回降级提示而不是"没有资料" """

# 教材检索默认相似度下限：过低会把无关片段塞给模型，反而助长幻觉
DEFAULT_MIN_SCORE = 0.3


async def _post_json(url: str, payload: dict, timeout: float = 30.0) -> Optional[dict]:
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        logger.error(f"[class_rag] POST {url} 失败: {type(e).__name__}: {e}")
        raise RetrievalError(f"检索服务不可用: {type(e).__name__}") from e


async def _get_class_courses(class_id: int) -> List[Dict[str, Any]]:
    """获取教学班关联的全部课程"""
    url = f"{service_url('xs-course')}/api/classes/{class_id}/courses"
    try:
        async with httpx.AsyncClient(timeout=10.0, trust_env=False) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            body = resp.json()
        if body.get("code") != 200:
            logger.warning(f"[class_rag] xs-course 返回非200: {body.get('message')}")
            return []
        return body.get("data") or []
    except Exception as e:
        logger.error(f"[class_rag] 获取课程列表失败: {type(e).__name__}: {e}")
        return []


async def _get_class_bound_textbooks(class_id: int) -> List[Dict[str, Any]]:
    """获取管理员教材库中绑定到该教学班、且已解析完成的教材"""
    url = f"{service_url('xs-book')}/api/textbooks"
    try:
        async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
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
            if not tid:
                continue
            status = str(tb.get("processStatus") or "")
            if status and status != "completed":
                continue
            textbooks.append({
                "textbookId": tid,
                "textbookTitle": tb.get("title") or "未命名教材",
                "totalPages": tb.get("totalPages") or 0,
                "courseId": None,
                "courseName": "",
            })
        return textbooks
    except Exception as e:
        logger.error(f"[class_rag] 获取教学班绑定教材失败: {type(e).__name__}: {e}")
        return []


async def _get_class_textbooks(class_id: int) -> List[Dict[str, Any]]:
    """教学班可用教材：只取管理员绑定到本班的教材（教材与课程已解耦）"""
    textbooks = await _get_class_bound_textbooks(class_id)
    logger.info(f"[class_rag] 教学班 {class_id} 绑定教材 {len(textbooks)} 本")
    return textbooks


async def retrieve_class_knowledge(
    class_id: int,
    query: str,
    top_k: int = 6,
    min_score: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    结构化检索教学班教材切片（供提示词先行注入）

    Returns:
        [{"textbookId","textbookTitle","startPage","endPage","content","score"}]
        按相似度降序，去重后截断到 top_k。
    """
    textbooks = await _get_class_textbooks(class_id)
    if not textbooks:
        return []
    # 用教材库标题校正切片里的历史标题，避免出现改名前后的不一致
    title_map = {t["textbookId"]: t["textbookTitle"] for t in textbooks}

    url = f"{service_url('xs-book')}/api/textbooks/search"
    # R3：一次请求覆盖本教学班全部教材（消除逐教材串行 N+1 与重复 embedding）
    ids = [tb["textbookId"] for tb in textbooks if tb.get("textbookId")]
    payload = {
        "query": query,
        "topK": top_k,
        "textbookIds": ids,
        "mode": "hybrid",
        "minScore": DEFAULT_MIN_SCORE if min_score is None else min_score,
        "tenantId": str(settings.TENANT_DEFAULT_ID),
    }
    body = await _post_json(url, payload)
    all_results: List[Dict[str, Any]] = []
    if body and body.get("code") == 200:
        for r in body.get("data") or []:
            tb_id = r.get("textbookId")
            r["_textbookId"] = tb_id
            r["textbookTitle"] = title_map.get(tb_id) or r.get("textbookTitle")
            all_results.append(r)

    all_results.sort(key=lambda r: r.get("score", 0.0), reverse=True)

    # 按内容去重，避免同一段内容多次出现
    deduped: List[Dict[str, Any]] = []
    seen = set()
    for r in all_results:
        key = (r.get("textbookId") or r.get("_textbookId"), r.get("startPage"), (r.get("content") or "")[:80])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)

    logger.info(
        f"[class_rag] 教学班 {class_id} 检索 '{query[:30]}': 命中 {len(all_results)}，去重后 {len(deduped)}"
    )
    return deduped[:top_k]


async def retrieve_class_courseware(
    class_id: int,
    query: str,
    top_k: int = 5,
    min_score: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """结构化检索教学班关联课程的课件切片"""
    courses = await _get_class_courses(class_id)
    course_ids = [c.get("id") for c in courses if c.get("id") is not None]
    if not course_ids:
        return []

    url = f"{service_url('xs-book')}/api/courseware/search"
    all_results: List[Dict[str, Any]] = []
    for cid in course_ids:
        payload = {"query": query, "topK": top_k, "textbookId": str(cid)}
        payload["minScore"] = DEFAULT_MIN_SCORE if min_score is None else min_score
        body = await _post_json(url, payload)
        if not body or body.get("code") != 200:
            continue
        all_results.extend(body.get("data") or [])

    all_results.sort(key=lambda r: r.get("score", 0.0), reverse=True)
    return all_results[:top_k]


def format_knowledge_results(results: List[Dict[str, Any]], empty_hint: str) -> str:
    """把结构化结果格式化为工具输出文本（带教材名与页码）"""
    if not results:
        return empty_hint
    lines = [f"检索到 {len(results)} 条相关结果：\n"]
    for i, r in enumerate(results, 1):
        start = r.get("startPage") or "?"
        end = r.get("endPage") or start
        page_text = f"第 {start} 页" if start == end else f"第 {start}-{end} 页"
        lines.append(
            f"--- 结果 {i} ---\n"
            f"教材：《{r.get('textbookTitle') or '未知教材'}》{page_text}\n"
            f"内容：{r.get('content') or ''}\n"
        )
    lines.append(
        "注意：以上结果只是候选片段，并不保证都与问题相关，请先判断相关性，不相关就忽略；"
        "引用时请使用「（《教材名》第 N 页）」格式标注来源。"
    )
    return "\n".join(lines)


def make_class_rag_tools(class_id: int) -> list:
    """构造绑定指定教学班的 RAG 工具（class_id 由服务端固定，模型无法更改）"""

    @tool
    async def search_class_knowledge(query: str, top_k: int = 5) -> str:
        """检索本教学班绑定教材的正文内容（仅限本班教材范围）。

        Args:
            query: 搜索关键词或问题描述
            top_k: 返回最相关的前 K 条结果，默认 5
        """
        results = await retrieve_class_knowledge(class_id, query, top_k)
        return format_knowledge_results(
            results,
            f"本教学班教材中未检索到与「{query}」相关的内容，请说明无教材依据后再基于通用知识补充。",
        )

    @tool
    async def search_class_courseware(query: str, top_k: int = 5) -> str:
        """检索本教学班关联课程的课件内容（仅限本班课程范围）。

        Args:
            query: 搜索关键词或问题描述
            top_k: 返回最相关的前 K 条结果，默认 5
        """
        results = await retrieve_class_courseware(class_id, query, top_k)
        return format_knowledge_results(results, f"本教学班课件中未检索到与「{query}」相关的内容。")

    @tool
    async def get_class_profile() -> str:
        """获取当前教学班的名称、授课教师、学生人数与名单、绑定教材清单、关联课程清单。"""
        # 延迟导入避免模块循环依赖
        from service.class_context import get_class_profile as _get_profile

        profile = await asyncio.to_thread(_get_profile, class_id)
        book_lines = [
            f"《{tb['title']}》（{tb.get('totalPages') or 0} 页）" for tb in profile.get("textbooks") or []
        ]
        return (
            f"教学班：{profile.get('className')}（ID: {profile.get('classId')}）\n"
            f"授课教师：{profile.get('teacherNames') or '未分配'}\n"
            f"学生人数：{profile.get('studentCount')}\n"
            f"绑定教材：{'、'.join(book_lines) if book_lines else '暂无'}\n"
            f"关联课程：{'、'.join(c['name'] for c in profile.get('courses') or []) or '暂无'}"
        )

    return [search_class_knowledge, search_class_courseware, get_class_profile]
