"""Query 重写（检索增强的第一跳）

目标：把学生口语化提问改写成**更适合检索**的表述，例如：
    "为啥路由表会变" -> "路由表 更新机制 原因"
纯规则版（无 LLM 也能用）保证可用性，LLM 版追求质量；两者都带缓存。

调用方拿到 (rewritten, mode)，mode 用于日志与指标（rule/llm/passthrough）。
"""

from __future__ import annotations

import logging
import re
from typing import Optional, Tuple

from agent.llm import get_llm

logger = logging.getLogger(__name__)

FILLERS = ("请问", "一下", "帮我", "我想知道", "能不能", "怎么", "为啥", "为什么", "是啥", "什么呢", "吗", "呢", "啊")
SYNONYMS = {
    "为啥": "原因",
    "怎么用": "使用方法",
    "会不会": "是否",
    "搞不清": "区别",
    "弄不明白": "原理",
}
_CACHE: dict[str, Tuple[str, str]] = {}


def rewrite_rule(query: str) -> str:
    """规则版：去口语填充词 + 术语替换 + 压缩空白"""
    text = query.strip()
    for word, repl in SYNONYMS.items():
        text = text.replace(word, repl)
    for filler in FILLERS:
        text = text.replace(filler, " ")
    text = re.sub(r"\s+", " ", text).strip(" ，。？！?!")
    return text or query.strip()


async def rewrite(query: str, llm_config: Optional[dict] = None) -> Tuple[str, str]:
    """返回 (改写后查询, 模式)；LLM 失败自动回退规则版"""
    if not query or not query.strip():
        return query, "passthrough"
    if query in _CACHE:
        return _CACHE[query]

    rule = rewrite_rule(query)
    if rule != query:
        _CACHE[query] = (rule, "rule")
        return rule, "rule"

    try:
        llm = get_llm(llm_config)
        result = await llm.ainvoke([("human",
            "把下面的学生提问改写成适合教材检索的关键词式查询（保留专有名词，不加解释，只输出改写结果）：\n"
            f"{query}")])
        text = (result.content if hasattr(result, "content") else str(result)).strip()
        if text and len(text) <= 80 and text != query:
            _CACHE[query] = (text, "llm")
            logger.info("query 重写: %s -> %s", query, text)
            return text, "llm"
    except Exception as e:  # noqa: BLE001
        logger.warning("query 重写降级: %s", e)

    _CACHE[query] = (query, "passthrough")
    return query, "passthrough"