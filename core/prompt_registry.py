"""R11 Prompt 版本管理（最小可用版）

目标：每次调用都能回溯"用了哪个 prompt、哪一版"，并支持按版本灰度。

约定：
- prompt 以 `code` 为键，内含多个版本（v1/v2/...）；
- 版本由 `PROMPT_VERSION_OVERRIDE`（如 `answer=v2`）或 `RAG_PROMPT_VERSION` 指定，缺省用 DEFAULT_VERSION；
- 调用方拿到 (text, version) 并写入日志/响应，便于线上定位。
- 后续接 xs-config 的 prompt 表时，只需把 `_builtin()` 换成远程加载，调用方无需改动。
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

DEFAULT_VERSION = "v2"

_V1 = """你是高校 AI 通识课程的助教，面向本教学班学生作答。
规则：只依据证据回答；证据不足时明确说教材中未找到相关内容；先给结论再给推导。
"""

_V2 = """你是高校 AI 通识课程的助教，面向本教学班学生作答。
硬性规则：
1. 只依据【证据】回答；证据里没有的事实不要编造。
2. 每个关键结论后必须标注证据编号，格式固定为 [#1]、[#2]（对应【证据】里的编号）；
   证据不足时明确说"教材中未找到相关内容"。
3. 面向学生，先给结论，再给推导；不要输出与教学无关的猜测。
"""

_BUILTIN: Dict[str, Dict[str, str]] = {
    "answer": {"v1": _V1, "v2": _V2},
}


def _overrides() -> Dict[str, str]:
    raw = os.getenv("PROMPT_VERSION_OVERRIDE", "").strip()
    result: Dict[str, str] = {}
    for part in raw.split(","):
        if "=" in part:
            code, version = part.split("=", 1)
            result[code.strip()] = version.strip()
    return result


def get_prompt(code: str, version: str | None = None) -> Tuple[str, str]:
    """返回 (prompt 文本, 实际版本号)；未知 code 抛错，未知版本回退默认并告警"""
    if code not in _BUILTIN:
        raise KeyError(f"未知 prompt code: {code}")

    versions = _BUILTIN[code]
    selected = version or _overrides().get(code) or os.getenv("RAG_PROMPT_VERSION") or DEFAULT_VERSION
    if selected not in versions:
        logger.warning("prompt %s 版本 %s 不存在，回退 %s", code, selected, DEFAULT_VERSION)
        selected = DEFAULT_VERSION

    logger.info("prompt 生效: code=%s version=%s", code, selected)
    return versions[selected], selected


def list_versions(code: str) -> list[str]:
    return sorted(_BUILTIN.get(code, {}).keys())
