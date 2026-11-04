"""
RAG Skill - 将 Elasticsearch 语义搜索 + 重排序封装为可插拔 Skill

功能：
1. 调用 xs-data 向量搜索接口进行语义检索
2. 对返回结果做相似度评分
3. 如果配置了重排序模型，对结果进行重排序
4. 将高评分结果作为参考上下文返回给大模型
"""

from typing import Optional, List
from langchain_core.tools import BaseTool
from langchain.tools import tool
from agent.skills import BaseSkill
from core.config import settings
import httpx
import json


# ==================== 重排序模型接口 ====================

class RerankerConfig:
    """重排序模型配置"""
    def __init__(self, enabled: bool = False, model: str = "", threshold: float = 0.3):
        self.enabled = enabled
        self.model = model
        self.threshold = threshold


# 默认：未启用重排序（后续可配置 BGE-Reranker 等模型）
_reranker_config = RerankerConfig(
    enabled=False,
    model="",
    threshold=0.3,
)


def set_reranker(enabled: bool, model: str = "", threshold: float = 0.3):
    """配置重排序模型"""
    _reranker_config.enabled = enabled
    _reranker_config.model = model
    _reranker_config.threshold = threshold


def get_reranker_config() -> RerankerConfig:
    """获取当前重排序配置"""
    return _reranker_config


async def _rerank(
    query: str,
    documents: List[dict],
    threshold: float,
) -> List[dict]:
    """
    对检索结果进行重排序。

    当前实现：基于文本相似度进行简单重排序（BM25 风格）。
    如果配置了专用重排序模型（如 BGE-Reranker-v2-m3），则调用该模型。

    Args:
        query: 查询文本
        documents: 检索结果列表
        threshold: 相似度阈值

    Returns:
        重排序后的结果列表
    """
    if not _reranker_config.enabled:
        # 未启用重排序，按原始分数排序返回
        return sorted(documents, key=lambda d: d.get("score", 0.0), reverse=True)

    if _reranker_config.model:
        # 如果有专用重排序模型，调用它
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    _reranker_config.model,
                    json={
                        "query": query,
                        "documents": [d.get("content", "") for d in documents],
                    },
                )
                resp.raise_for_status()
                rerank_scores = resp.json()

            # 用重排序分数替换原始分数
            for i, doc in enumerate(documents):
                if i < len(rerank_scores):
                    doc["rerank_score"] = float(rerank_scores[i])
                    doc["score"] = float(rerank_scores[i])

            return sorted(documents, key=lambda d: d.get("score", 0.0), reverse=True)

        except Exception:
            # 重排序失败，回退到原始排序
            pass

    # 简单重排序：基于关键词匹配度
    query_terms = set(query.lower().split())
    for doc in documents:
        content = doc.get("content", "").lower()
        if query_terms:
            match_count = sum(1 for term in query_terms if term in content)
            doc["rerank_score"] = match_count / len(query_terms)
            # 混合原始分数和关键词匹配分数
            doc["score"] = 0.6 * doc.get("score", 0.0) + 0.4 * doc["rerank_score"]

    return sorted(documents, key=lambda d: d.get("score", 0.0), reverse=True)


# ==================== RAG 检索工具 ====================

@tool
async def search_knowledge_base_advanced(
    query: str,
    textbook_id: Optional[str] = None,
    top_k: int = 10,
    min_score: Optional[float] = None,
    use_rerank: bool = True,
) -> str:
    """
    高级语义搜索教材知识库，支持重排序。

    与 search_knowledge_base 相比，此工具：
    1. 检索更多候选结果（top_k 默认 10）
    2. 对结果进行重排序（如果配置了重排序模型）
    3. 过滤低分结果
    4. 返回带页码位置的详细结果

    Args:
        query: 搜索关键词或问题描述
        textbook_id: 可选，限定在指定教材 ID 内搜索
        top_k: 返回最相关的前 K 条结果，默认 10
        min_score: 可选，最低相似度分数阈值（0~1）
        use_rerank: 是否使用重排序，默认 True

    Returns:
        格式化后的搜索结果文本，包含教材标题、页码、内容及相似度分数
    """
    url = f"{settings.XS_DATA_BASE_URL}/api/textbooks/search"
    payload = {
        "query": query,
        "topK": top_k,
    }
    if textbook_id:
        payload["textbookId"] = textbook_id
    if min_score is not None:
        payload["minScore"] = min_score

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            body = resp.json()

        if body.get("code") != 200:
            return f"检索服务返回异常: {body.get('message', '未知错误')}"

        results = body.get("data", [])
        if not results:
            return f"未找到与「{query}」相关的教材内容。"

        # 重排序
        if use_rerank and len(results) > 1:
            results = await _rerank(query, results, _reranker_config.threshold)

        # 过滤低分结果
        threshold = min_score if min_score is not None else _reranker_config.threshold
        filtered = [r for r in results if r.get("score", 0.0) >= threshold] if threshold > 0 else results

        if not filtered:
            return f"未找到与「{query}」相关的高质量教材内容（相似度阈值: {threshold}）。"

        lines = [f"找到 {len(filtered)} 条高相关结果：\n"]
        for i, r in enumerate(filtered, 1):
            title = r.get("textbookTitle", "未知教材")
            chunk_idx = r.get("chunkIndex", "?")
            start_page = r.get("startPage", "?")
            end_page = r.get("endPage", "?")
            content = r.get("content", "")
            score = r.get("score", 0.0)
            rerank_score = r.get("rerank_score", None)

            score_info = f"相似度：{score:.4f}"
            if rerank_score is not None:
                score_info += f"（重排序：{rerank_score:.4f}）"

            page_info = f"第{start_page}页"
            if start_page != end_page:
                page_info += f"-{end_page}页"

            lines.append(
                f"--- 结果 {i}（{page_info}）---\n"
                f"教材：{title}\n"
                f"切片：第 {chunk_idx} 块\n"
                f"{score_info}\n"
                f"内容：{content}\n"
            )

        return "\n".join(lines)

    except httpx.RequestError as e:
        return f"检索服务连接失败: {e}"
    except Exception as e:
        return f"检索过程发生异常: {e}"


# ==================== RAG Skill ====================

class RAGSkill(BaseSkill):
    """RAG 检索 Skill - 封装教材知识库搜索能力"""

    @property
    def name(self) -> str:
        return "rag"

    @property
    def description(self) -> str:
        return "教材知识库 RAG 检索，支持语义搜索和重排序，返回教材中的具体页码位置"

    @property
    def tools(self) -> List[BaseTool]:
        return [search_knowledge_base_advanced]

    async def load(self):
        """加载 RAG Skill：检查 xs-data 服务连接"""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{settings.XS_DATA_BASE_URL}/api/textbooks")
                if resp.status_code == 200:
                    print(f"[RAGSkill] xs-data 服务连接正常")
                else:
                    print(f"[RAGSkill] xs-data 服务响应异常: {resp.status_code}")
        except Exception as e:
            print(f"[RAGSkill] xs-data 服务连接失败: {e}，RAG 功能可能不可用")

    async def unload(self):
        """卸载 RAG Skill"""
        print(f"[RAGSkill] 已卸载")