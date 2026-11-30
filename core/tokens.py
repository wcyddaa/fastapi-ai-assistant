"""轻量 token 估算（不引入额外依赖）

中文场景下 `len(text)//4` 会把用量低估 4 倍左右（1 个汉字约 1 token），
这里按「CJK 字符 1:1 + 其余 4 字符≈1」估算，用于历史裁剪与用量兜底。
"""

from __future__ import annotations


def count_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = 0
    for ch in text:
        code = ord(ch)
        # 常用汉字 + 中文标点 + 全角符号
        if 0x4E00 <= code <= 0x9FFF or 0x3000 <= code <= 0x303F or 0xFF00 <= code <= 0xFFEF:
            cjk += 1
    others = max(len(text) - cjk, 0)
    return max(cjk + others // 4, 1)


def trim_by_budget(items, budget: int, text_of=lambda m: m.content):
    """从最新往回取，直到超过预算；返回保持原顺序的列表"""
    kept = []
    used = 0
    for item in reversed(items):
        cost = count_tokens(text_of(item))
        if used + cost > budget and kept:
            break
        kept.append(item)
        used += cost
    return list(reversed(kept))
