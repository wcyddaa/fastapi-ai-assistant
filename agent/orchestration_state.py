"""多智能体编排状态（Supervisor 图使用）

与单 Agent 的 AgentState 分开：编排层的状态是"任务级"的，
包含意图、计划、检索证据、批改结果、学习路径、自检结论等字段，
最终由 finalize 汇总成一个回答。
"""

from __future__ import annotations

from typing import Any, Dict, List

from langgraph.graph import MessagesState


class SupervisorState(MessagesState):
    # ---- 上下文 ----
    class_id: int = 0
    student_name: str = ""
    tenant_id: int = 1

    # ---- 结构化入参（批改/路径接口用）----
    input_payload: Dict[str, Any] = {}

    # ---- 规划 ----
    intent: str = ""          # qa | grading | path | assessment
    needs_retrieval: bool = True
    plan: List[str] = []

    # ---- 证据 ----
    documents: List[Dict[str, Any]] = []
    citations: List[Dict[str, Any]] = []

    # ---- 产物 ----
    answer: str = ""
    grading: Dict[str, Any] = {}
    path: Dict[str, Any] = {}

    # ---- 可回溯元信息 ----
    critique: Dict[str, Any] = {}
    rewritten_query: str = ""
    prompt_version: str = ""
    rerank_source: str = ""
    degraded: List[str] = []
