"""
HomeworkAgent 的 LangGraph 配置

作业生成助手的执行图（单智能体，结构化输出）：
  START → LLM（with_structured_output）→ END

LLM 使用 with_structured_output 同时输出：
- introduction：纯文本作业内容介绍
- file_content：Markdown 格式作业文件
"""

from agent.state import AgentState
from agent.nodes.llm_node import call_model_structured
from agent.graphs.base_graph import build_graph_from_config


def build_homework_graph(tools: list, system_prompt: str):
    """构建 HomeworkAgent 的 LangGraph（结构化输出，无需工具循环）"""
    return build_graph_from_config(
        state_class=AgentState,
        nodes={"llm": call_model_structured},
        conditional=None,  # 无工具调用，直接结束
        edges=[],
        start_node="llm",
    )