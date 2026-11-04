"""
工具执行节点

执行 LLM 请求的工具调用。
"""

from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import ToolNode


async def tool_node(state: dict, config: RunnableConfig) -> dict:
    """
    工具执行节点

    从 config 中获取 tools，执行 LLM 请求的工具调用。
    使用 LangGraph 预置的 ToolNode 处理工具执行。
    """
    run_config = config.get("configurable", {})
    tools = run_config.get("tools", [])

    node = ToolNode(tools)
    return await node.ainvoke(state, config)