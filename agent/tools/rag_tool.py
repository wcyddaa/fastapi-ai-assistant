"""
RAG 检索工具 - 调用 xs-data 服务进行语义搜索

通过 xs-data 的 /api/textbooks/search 接口，对教材知识库进行
向量语义检索，返回最相关的切片内容。
"""

from typing import Optional
from langchain.tools import tool
from core.config import settings
from core.discovery import service_url
import httpx


@tool
async def search_knowledge_base(
    query: str,
    textbook_id: Optional[str] = None,
    top_k: int = 5,
    min_score: Optional[float] = None,
    start_page: Optional[int] = None,
    end_page: Optional[int] = None,
) -> str:
    """
    语义搜索教材知识库，检索与 query 最相关的教材内容切片。

    Args:
        query: 搜索关键词或问题描述
        textbook_id: 可选，限定在指定教材 ID 内搜索
        top_k: 返回最相关的前 K 条结果，默认 5
        min_score: 可选，最低相似度分数阈值（0~1）
        start_page: 可选，起始页码（筛选 endPage >= start_page 的切片）
        end_page: 可选，结束页码（筛选 startPage <= end_page 的切片）

    Returns:
        格式化后的搜索结果文本，包含教材标题、页码、段落编号、内容及相似度分数
    """
    url = f"{service_url('xs-book')}/api/textbooks/search"
    payload = {
        "query": query,
        "topK": top_k,
    }
    if textbook_id:
        payload["textbookId"] = textbook_id
    if min_score is not None:
        payload["minScore"] = min_score
    if start_page is not None:
        payload["startPage"] = start_page
    if end_page is not None:
        payload["endPage"] = end_page

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            body = resp.json()

        if body.get("code") != 200:
            return f"检索服务返回异常: {body.get('message', '未知错误')}"

        results = body.get("data", [])
        if not results:
            return f"未找到与「{query}」相关的教材内容，请基于通用知识回答。"

        lines = [f"找到 {len(results)} 条相关结果：\n"]
        for i, r in enumerate(results, 1):
            title = r.get("textbookTitle", "未知教材")
            chunk_idx = r.get("chunkIndex", "?")
            start_page_val = r.get("startPage", "?")
            end_page_val = r.get("endPage", "?")
            para_idx = r.get("paragraphIndex")
            content = r.get("content", "")
            score = r.get("score", 0.0)

            # 构建位置描述
            location_parts = [f"切片：第 {chunk_idx} 块"]
            if start_page_val == end_page_val:
                location_parts.append(f"页码：第 {start_page_val} 页")
            else:
                location_parts.append(f"页码：第 {start_page_val}-{end_page_val} 页")
            if para_idx is not None:
                location_parts.append(f"段落：第 {para_idx} 段")
            location = " | ".join(location_parts)

            lines.append(
                f"--- 结果 {i} ---\n"
                f"教材：{title}\n"
                f"{location}\n"
                f"相似度：{score:.4f}\n"
                f"内容：{content}\n"
            )

        return "\n".join(lines)

    except httpx.RequestError as e:
        return f"检索服务连接失败: {e}"
    except Exception as e:
        return f"检索过程发生异常: {e}"


@tool
async def search_courseware(
    query: str,
    course_id: Optional[int] = None,
    top_k: int = 5,
) -> str:
    """
    语义搜索课件知识库，检索与 query 最相关的课件页面内容。

    Args:
        query: 搜索关键词或问题描述
        course_id: 可选，限定在指定课程ID的课件内搜索
        top_k: 返回最相关的前 K 条结果，默认 5

    Returns:
        格式化后的搜索结果文本，包含课件标题、页码、内容及相似度分数
    """
    url = f"{service_url('xs-book')}/api/courseware/search"
    payload = {
        "query": query,
        "topK": top_k,
    }
    if course_id is not None:
        payload["textbookId"] = str(course_id)

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            body = resp.json()

        if body.get("code") != 200:
            return f"课件检索服务返回异常: {body.get('message', '未知错误')}"

        results = body.get("data", [])
        if not results:
            return f"未找到与「{query}」相关的课件内容。"

        lines = [f"课件检索 - 找到 {len(results)} 条相关结果：\n"]
        for i, r in enumerate(results, 1):
            title = r.get("textbookTitle", "未知课件")
            page = r.get("startPage", "?")
            content = r.get("content", "")
            score = r.get("score", 0.0)

            lines.append(
                f"--- 课件结果 {i} ---\n"
                f"课件：{title}\n"
                f"页码：第 {page} 页\n"
                f"相似度：{score:.4f}\n"
                f"内容：{content}\n"
            )

        return "\n".join(lines)

    except httpx.RequestError as e:
        return f"课件检索服务连接失败: {e}"
    except Exception as e:
        return f"课件检索过程发生异常: {e}"