"""
基础图构建器

封装 StateGraph 的公共构建逻辑，各 Agent 图只需提供配置字典即可。
消除 chat_graph / homework_graph 中的重复样板代码。
"""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from typing import Callable, Dict, List, Tuple, Any


class GraphBuilder:
    """LangGraph 构建器工厂"""

    def __init__(self, state_class):
        self.builder = StateGraph(state_class)
        self._checkpointer = MemorySaver()

    def add_nodes(self, nodes: Dict[str, Callable]) -> "GraphBuilder":
        """批量添加节点"""
        for name, fn in nodes.items():
            self.builder.add_node(name, fn)
        return self

    def add_edges(self, edges: List[Tuple[str, str]]) -> "GraphBuilder":
        """批量添加边"""
        for src, dst in edges:
            self.builder.add_edge(src, dst)
        return self

    def add_conditional(
        self,
        source: str,
        router: Callable,
        routes: Dict[str, str],
    ) -> "GraphBuilder":
        """添加条件边"""
        self.builder.add_conditional_edges(source, router, routes)
        return self

    def compile(self) -> Any:
        """编译图，返回 CompiledStateGraph"""
        return self.builder.compile(
            checkpointer=self._checkpointer,
            interrupt_before=None,
            interrupt_after=None,
        )


def build_graph_from_config(
    state_class,
    nodes: Dict[str, Callable],
    edges: List[Tuple[str, str]],
    conditional: Dict[str, Tuple[Callable, Dict[str, str]]] = None,
    start_node: str = "llm",
) -> Any:
    """
    从配置字典构建编译后的 LangGraph

    Args:
        state_class: 状态类
        nodes: 节点映射 {"llm": call_model, "tools": tool_node}
        edges: 边列表 [("llm", "tools"), ("tools", "llm")]
        conditional: 条件路由 {"llm": (router, {"continue": "tools", "end": END})}
        start_node: 起始节点名

    Returns:
        CompiledStateGraph
    """
    builder = GraphBuilder(state_class)
    builder.add_nodes(nodes)

    # 起始边
    builder.add_edges([(START, start_node)])

    # 条件边
    if conditional:
        for source, (router, routes) in conditional.items():
            builder.add_conditional(source, router, routes)

    # 普通边
    builder.add_edges(edges)

    return builder.compile()