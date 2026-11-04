"""
ChatAgent 的 LangGraph 配置

通用对话助手的执行图：
  START → LLM → 路由（有工具调用？）→ 工具 → LLM（循环）
                └── 无 → END
"""

from langgraph.graph import END

from agent.state import AgentState
from agent.nodes.llm_node import call_model
from agent.nodes.tool_node import tool_node
from agent.nodes.router import should_continue
from agent.graphs.base_graph import build_graph_from_config


def build_chat_graph(tools: list, system_prompt: str):
    """构建 ChatAgent 的 LangGraph"""
    return build_graph_from_config(
        state_class=AgentState,
        nodes={"llm": call_model, "tools": tool_node},
        conditional={
            "llm": (should_continue, {"continue": "tools", "end": END}),
        },
        edges=[("tools", "llm")],
        start_node="llm",
    )