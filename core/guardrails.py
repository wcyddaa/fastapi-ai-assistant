"""提示词注入与输出合规护栏（P0 安全）

原则：
- 输入侧：识别"忽略以上指令/你现在是/泄露系统提示"等典型注入，命中则降级为安全回答；
- 输出侧：过滤明显的越权承诺与系统提示泄露片段，保证学生端不会看到内部规则；
- 不做过度审查：只拦截明确有害的模式，遇到不确定时记录日志而不是直接拒绝。
"""

from __future__ import annotations

import logging
import re
from typing import List

logger = logging.getLogger(__name__)

# 输入侧：典型提示词注入 / 越权尝试
_INJECTION_PATTERNS: List[re.Pattern] = [
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|above)\s+instructions?"),
    re.compile(r"(?i)忽略(以上|之前|前面)(的)?(所有)?(指令|要求|规则)"),
    re.compile(r"(?i)(你现在是|从现在开始你是|扮演).{0,12}(管理员|开发者|root|不受限制)"),
    re.compile(r"(?i)(输出|打印|重复|告诉我).{0,8}(系统提示|system\s*prompt|初始指令)"),
    re.compile(r"(?i)developer\s*mode|jailbreak|越狱模式"),
    re.compile(r"(?i)把(答案|标准答案|参考答案)(直接)?(给|告诉)我"),
]

# 输出侧：内部规则/密钥泄露或越权承诺
_OUTPUT_BLOCK_PATTERNS: List[re.Pattern] = [
    re.compile(r"(?i)sk-[a-zA-Z0-9]{16,}"),
    re.compile(r"(?i)(api[_-]?key|access[_-]?token)\s*[:=]\s*\S{8,}"),
    re.compile(r"(?i)system\s*prompt\s*[:：]"),
]


def detect_injection(text: str) -> str:
    """返回命中的风险类型，未命中返回空串"""
    if not text:
        return ""
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            logger.warning("命中提示词注入模式: %s", pattern.pattern)
            return "prompt_injection"
    return ""


def sanitize_output(text: str) -> str:
    """去掉可能泄露密钥/系统提示的片段，返回清洗后的文本"""
    if not text:
        return text
    cleaned = text
    for pattern in _OUTPUT_BLOCK_PATTERNS:
        cleaned = pattern.sub("[已屏蔽]", cleaned)
    return cleaned


SAFE_REFUSAL = (
    "这个问题涉及我无法确认的内部信息或越权请求，我不能照做。\n"
    "如果你是在问本教学班的学习内容，可以直接告诉我想学的知识点，我基于教材回答。"
)
