"""LangGraph 图定义包"""

from agent.graphs.chat_graph import build_chat_graph
from agent.graphs.homework_graph import build_homework_graph

__all__ = ["build_chat_graph", "build_homework_graph"]