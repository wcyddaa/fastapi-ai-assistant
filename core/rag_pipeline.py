"""RAG 后处理：证据预算、引用契约、检索失败分类（纯函数，可单测）

这三个能力对应缺陷报告里的 R6 / R7 / R10：
- R6 引用契约：模型只输出 `[#i]`，由服务端按编号回填真实来源；编号越界视为"编造引用"并剔除；
- R7 失败分类：区分"确实没有命中"和"检索服务异常"，后者要显式降级而不是伪装成没资料；
- R10 证据预算：按 token 预算裁剪证据，避免 top6 × 1500 字顶满上下文。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple

from core.tokens import count_tokens

_CITE_PATTERN = re.compile(r"\[#(\d+)\]")


@dataclass
class RetrievalStatus:
    status: str          # hit | no_hit | service_error
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "hit"


def classify(documents: List[Dict[str, Any]], had_error: bool = False) -> RetrievalStatus:
    """检索结果分类：SERVICE_ERROR 优先于 NO_HIT"""
    if had_error:
        return RetrievalStatus("service_error", "检索服务异常")
    if not documents:
        return RetrievalStatus("no_hit", "本教学班资料中未检索到相关内容")
    return RetrievalStatus("hit")


def trim_evidence(documents: List[Dict[str, Any]], budget_tokens: int) -> Tuple[List[Dict[str, Any]], int]:
    """按 token 预算保留证据，返回 (保留的证据, 丢弃条数)"""
    if budget_tokens <= 0:
        return list(documents), 0
    kept: List[Dict[str, Any]] = []
    used = 0
    for doc in documents:
        cost = count_tokens(str(doc.get("content") or ""))
        if kept and used + cost > budget_tokens:
            continue
        kept.append(doc)
        used += cost
    return kept, len(documents) - len(kept)


def extract_citations(answer: str, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
    """解析答案里的 [#i]，返回合法引用、越界引用、以及清洗后的答案"""
    refs: List[int] = [int(m.group(1)) for m in _CITE_PATTERN.finditer(answer or "")]
    total = len(documents or [])
    valid = sorted({r for r in refs if 1 <= r <= total})
    invalid = sorted({r for r in refs if r < 1 or r > total})

    cleaned = answer or ""
    if invalid:
        # 越界引用直接剔除，避免"假引用"增强可信度错觉
        cleaned = _CITE_PATTERN.sub(lambda m: "" if int(m.group(1)) in invalid else m.group(0), cleaned)

    citations = []
    for idx in valid:
        doc = documents[idx - 1]
        citations.append({
            "index": idx,
            "textbookTitle": doc.get("textbookTitle"),
            "startPage": doc.get("startPage"),
            "endPage": doc.get("endPage"),
            "score": doc.get("score"),
        })
    return {
        "refs": refs,
        "valid": valid,
        "invalid": invalid,
        "citations": citations,
        "answer": cleaned,
        "grounded": bool(valid) and not invalid,
    }


def citation_block(citations: Iterable[Dict[str, Any]]) -> str:
    """把引用渲染成给前端展示的短文本"""
    lines = []
    for c in citations:
        page = c.get("startPage")
        end = c.get("endPage") or page
        page_text = f"第{page}页" if page == end else f"第{page}-{end}页"
        lines.append(f"[#{c['index']}]《{c.get('textbookTitle') or '教材'}》{page_text}")
    return "\n".join(lines)
