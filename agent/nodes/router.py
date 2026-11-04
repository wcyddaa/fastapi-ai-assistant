"""
路由节点

判断 LLM 是否请求了工具调用，决定下一步是继续执行工具还是结束。
"""

from typing import Literal
from langchain_core.messages import BaseMessage


def should_continue(state: dict) -> Literal["continue", "end"]:
    """
    条件路由函数

    检查最后一条消息是否有 tool_calls。
    - 有 → "continue"（进入工具节点）
    - 无 → "end"（结束）
    """
    messages = state.get("messages", [])
    if not messages:
        return "end"

    last_message = messages[-1]
    if isinstance(last_message, BaseMessage) and hasattr(last_message, "tool_calls"):
        if last_message.tool_calls:
            return "continue"

    return "end"