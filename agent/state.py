"""
LangGraph 状态定义

基于 LangGraph 的 MessagesState 扩展，添加 Agent 专用状态字段。
支持结构化输出（introduction + file_content），单次调用同时生成介绍和文件内容。
"""

from typing import List, Dict, Any, Optional
from langgraph.graph import MessagesState
from langchain_core.messages import AnyMessage


class AgentState(MessagesState):
    """Agent 状态，继承 LangGraph 标准消息状态"""

    # 当前 Agent 类型
    agent_type: str = ""

    # 结构化输出字段 — 单智能体同时生成介绍和文件内容
    introduction: str = ""       # 纯文本介绍（展示给用户看）
    file_content: str = ""       # 文件实际内容（Markdown 等）
    file_type: str = "md"        # 文件类型：md / pdf / docx / csv
    filename: str = ""           # 文件名

    # 额外上下文（供 Skill / MCP 使用）
    context: Dict[str, Any] = {}

    # 会话 ID（用于 Redis 存储）
    session_id: str = ""

    # 降级标记（如结构化输出失败退回纯文本），供上层提示用户
    degraded: List[str] = []