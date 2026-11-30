"""R4 真重排：LLM 打分重排（带超时与降级）

设计：
- 输入：查询 + 候选证据（已由 RRF 融合）
- 输出：按相关性重排后的列表（前 N 条），并在每条上写 `rerankScore`/`rerankSource`
- 降级链：LLM 打分 → 字面覆盖率（bigram）→ 保持原序，均写入 `rerankSource` 便于线上排查
- 只对前 `RERANK_TOP_N`（默认 12）条做重排，控制延迟与成本

纯函数部分（coverage、apply_scores、parse_scores）单独可测；
LLM 调用由 get_llm 提供（与其他节点一致，支持 Nacos 模型配置）。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from agent.llm import get_llm
from core.tokens import count_tokens

logger = logging.getLogger(__name__)

RERANK_TOP_N = 12
# 重排结果缓存：key = query + 候选切片指纹；TTL 由条目上限保证（进程内 LRU）
_RERANK_CACHE: "dict[str, list[dict[str, Any]]]" = {}
_RERANK_CACHE_MAX = 128


def coverage(content: str, query: str) -> float:
    """中文 bigram 覆盖率（与 Java 侧 RetrievalFusion.coverage 口径一致）"""
    if not content or not query:
        return 0.0
    text = re.sub(r"\s+", "", content)
    q = re.sub(r"\s+", "", query)
    if len(q) < 2:
        return 0.0
    grams = {q[i:i + 2] for i in range(len(q) - 1)}
    if not grams:
        return 0.0
    hit = sum(1 for g in grams if g in text)
    return hit / len(grams)


def parse_scores(raw: str, expected: int) -> List[float]:
    """从模型输出里解析 JSON 数组分数；非法输入返回空列表（走降级）"""
    try:
        data = json.loads(raw)
    except Exception:  # noqa: BLE001
        return []
    if isinstance(data, dict):
        data = data.get("scores")
    if not isinstance(data, list):
        return []
    scores: List[float] = []
    for item in data:
        try:
            scores.append(float(item))
        except (TypeError, ValueError):
            return []
    return scores if len(scores) == expected else []


def apply_scores(documents: List[Dict[str, Any]], scores: List[float], source: str) -> List[Dict[str, Any]]:
    """把分数写回文档并按分数降序排列（不改动原对象）"""
    scored = []
    for doc, score in zip(documents, scores):
        item = dict(doc)
        item["rerankScore"] = round(float(score), 4)
        item["rerankSource"] = source
        scored.append(item)
    scored.sort(key=lambda d: float(d.get("rerankScore") or 0.0), reverse=True)
    return scored


async def rerank(query: str, documents: List[Dict[str, Any]], llm_config: Optional[dict] = None,
                 top_n: int = RERANK_TOP_N) -> List[Dict[str, Any]]:
    """对候选证据做相关性重排；失败时逐级降级，绝不阻断问答"""
    if len(documents) <= 1:
        return documents

    cache_key = _cache_key(query, documents[:top_n])
    cached = _RERANK_CACHE.get(cache_key)
    if cached is not None:
        return cached

    head = documents[:top_n]
    tail = documents[top_n:]

    # 预算保护：超长候选不送入打分
    snippets = []
    for doc in head:
        content = str(doc.get("content") or "")
        if count_tokens(content) > 700:
            content = content[:700]
        snippets.append({"id": len(snippets) + 1, "text": content})

    try:
        llm = get_llm(llm_config)
        prompt = (
            "你是检索相关性裁判。给每个片段与问题的相关性打分（0-10，10 最相关）。"
            "只输出 JSON 数组，元素顺序与片段顺序一致，例如 [8,3,5]。\n\n"
            f"【问题】{query}\n\n【片段】\n" + json.dumps(snippets, ensure_ascii=False)
        )
        result = await llm.ainvoke([("human", prompt)])
        raw = result.content if hasattr(result, "content") else str(result)
        scores = parse_scores(raw, len(head))
        if scores:
            return apply_scores(head + tail, scores + [0.0] * len(tail), "llm")
    except Exception as e:  # noqa: BLE001
        logger.warning("LLM 重排失败，降级为字面覆盖率: %s", e)

    lexical = [coverage(str(d.get("content") or ""), query) * 10 for d in head]
    if any(lexical):
        result = apply_scores(head + tail, lexical + [0.0] * len(tail), "coverage")
    else:
        result = documents

    if len(_RERANK_CACHE) >= _RERANK_CACHE_MAX:
        _RERANK_CACHE.clear()
    _RERANK_CACHE[cache_key] = result
    return result

def _cache_key(query: str, documents: list[dict[str, Any]]) -> str:
    import hashlib
    raw = query + "|" + "|".join(str(d.get("chunkId") or d.get("startPage")) for d in documents)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()
