"""
联网搜索工具 - 使用 DuckDuckGo 进行网页搜索
"""
from typing import Optional
from langchain.tools import tool
import httpx
import json


@tool
async def web_search(
    query: str,
    max_results: int = 5,
) -> str:
    """
    联网搜索工具，用于获取教材外的实时信息。

    Args:
        query: 搜索关键词
        max_results: 返回的最大结果数，默认 5

    Returns:
        格式化后的搜索结果文本
    """
    url = "https://api.duckduckgo.com/"
    params = {
        "q": query,
        "format": "json",
        "no_html": 1,
        "skip_disambig": 1,
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        results = []

        # 提取摘要
        abstract = data.get("AbstractText", "")
        if abstract:
            abstract_url = data.get("AbstractURL", "")
            results.append(f"摘要：{abstract}\n来源：{abstract_url}")

        # 提取相关主题
        related = data.get("RelatedTopics", [])
        count = 0
        for topic in related:
            if count >= max_results:
                break
            if isinstance(topic, dict):
                text = topic.get("Text", "")
                url_topic = topic.get("FirstURL", "")
                if text:
                    results.append(f"- {text}\n  链接：{url_topic}")
                    count += 1

        if not results:
            # 尝试使用备用搜索方式
            return await _fallback_search(query, max_results)

        return "\n\n".join(results)

    except Exception as e:
        return await _fallback_search(query, max_results)


async def _fallback_search(query: str, max_results: int = 5) -> str:
    """备用搜索：使用 Bing 搜索"""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://www.bing.com/search",
                params={"q": query},
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
            )
            # 简单返回：告知模型搜索结果有限
            return f"联网搜索「{query}」完成。由于搜索限制，请访问 https://www.bing.com/search?q={query.replace(' ', '+')} 查看完整结果。"
    except Exception as e:
        return f"联网搜索失败: {e}。建议检查网络连接或稍后重试。"