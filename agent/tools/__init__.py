"""
工具包 - 包含 Agent 可用的各种工具函数。

每个工具独立一个文件，通过 __init__.py 统一导出，
确保外部导入路径不变（from agent.tools import ...）。
"""

from agent.tools.time_tool import get_current_time
from agent.tools.calculate_tool import calculate
from agent.tools.rag_tool import search_knowledge_base, search_courseware
from agent.tools.web_search_tool import web_search
from agent.tools.class_rag_tool import (
    make_class_rag_tools,
    retrieve_class_knowledge,
    retrieve_class_courseware,
)

__all__ = [
    "get_current_time",
    "calculate",
    "search_knowledge_base",
    "search_courseware",
    "web_search",
    "make_class_rag_tools",
    "retrieve_class_knowledge",
    "retrieve_class_courseware",
]