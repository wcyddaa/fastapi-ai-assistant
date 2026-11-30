"""Supervisor 多智能体编排图

         ┌────────────┐
         │   plan     │  意图识别 + 规划（护栏在此拦截注入）
         └─────┬──────┘
     ┌─────────┼──────────────┬───────────────┐
     ▼         ▼              ▼               ▼
  grading    path        qa/assessment    blocked
     │         │              │               │
     │         │        ┌─────▼─────┐         │
     │         │        │ retrieve  │ 教材+课件 │
     │         │        └─────┬─────┘         │
     │         │        ┌─────▼─────┐         │
     │         │        │  answer   │ 带引用作答 │
     │         │        └─────┬─────┘         │
     └─────────┴──────────────┼───────────────┘
                              ▼
                         ┌─────────┐
                         │ critic  │ 引用校验/脱敏
                         └────┬────┘
                              ▼
                         ┌─────────┐
                         │finalize │ 汇总输出
                         └─────────┘
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agent.nodes.supervisor_nodes import (
    answer_node,
    critic_node,
    finalize_node,
    grade_node,
    path_node,
    plan_node,
    retrieve_node,
)
from agent.orchestration_state import SupervisorState

_ROUTE_MAP = {
    "qa": "retrieve",
    "assessment": "retrieve",
    "grading": "grade",
    "path": "path",
    "blocked": "finalize",
}


def _route_after_plan(state: SupervisorState) -> str:
    return _ROUTE_MAP.get(state.get("intent") or "qa", "retrieve")


def build_supervisor_graph(tools=None, system_prompt: str | None = None):
    """构建并编译 Supervisor 图。

    参数保持与 AgentConfig.build_graph_func 一致（tools/system_prompt 在编排层由节点自行取用），
    这样注册表无需特殊处理。
    """
    graph = StateGraph(SupervisorState)
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_node("grade", grade_node)
    graph.add_node("path", path_node)
    graph.add_node("critic", critic_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", _route_after_plan, {
        "retrieve": "retrieve",
        "grade": "grade",
        "path": "path",
        "finalize": "finalize",
    })
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", "critic")
    graph.add_edge("grade", "critic")
    graph.add_edge("path", "critic")
    graph.add_edge("critic", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()
