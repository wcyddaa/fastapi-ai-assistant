"""
提问分析智能体 - 分析学生最近20条对话的提问倾向

从 Redis 读取用户最近20条对话，使用 LLM 分析：
- 提问主题分布
- 提问类型（概念理解/应用实践/拓展探索）
- 学习投入度
- 学习风格
- 改进建议
"""
import json
import logging
from typing import TypedDict

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from core.config import settings
from core.conversation_store import get_recent_conversations

logger = logging.getLogger(__name__)


# ==================== State ====================

class QuestionAnalysisState(TypedDict):
    student_id: int
    class_id: int
    recent_conversations: list | None
    analysis_json: dict | None
    error: str | None


# ==================== 数据加载 ====================

async def load_recent_conversations(state: QuestionAnalysisState) -> dict:
    """从 Redis 加载用户最近20条对话"""
    student_id = state["student_id"]
    conversations = await get_recent_conversations(student_id, limit=20)
    if not conversations:
        logger.warning(f"学生 {student_id} 无最近对话记录")
    return {"recent_conversations": conversations}


# ==================== 分析 ====================

def build_analysis_prompt(state: QuestionAnalysisState) -> dict:
    """构建提问分析提示词"""
    conversations = state.get("recent_conversations") or []
    student_id = state["student_id"]

    prompt = f"""你是一位学习行为分析师，请分析以下学生的提问记录。

## 学生信息
- 学生ID: {student_id}
- 最近对话数: {len(conversations)}

## 对话记录
"""
    for i, conv in enumerate(conversations, 1):
        role_label = "提问" if conv.get("role") == "user" else "回答"
        content = conv.get("content", "")[:200]
        topics = conv.get("topics", "")
        prompt += f"{i}. [{role_label}] {content}"
        if topics:
            prompt += f" (主题: {topics})"
        prompt += "\n"

    prompt += """
请以 JSON 格式输出分析结果：
{
  "student_id": 数字,
  "total_questions": 数字,
  "top_topics": [{"topic": "主题名", "count": 数字}],
  "question_types": [{"type": "概念理解/应用实践/拓展探索", "percentage": 数字}],
  "engagement_level": "高/中/低",
  "learning_style": "主动探索型/任务驱动型/基础巩固型",
  "summary": "一句话总结该学生的提问倾向",
  "suggestions": ["建议1", "建议2"]
}

只输出 JSON，不要其他内容。"""
    return {"analysis_json": None, "error": None}


def analyze(state: QuestionAnalysisState) -> dict:
    """调用 LLM 分析提问倾向"""
    conversations = state.get("recent_conversations") or []
    if not conversations:
        return {
            "analysis_json": {"error": "无对话记录", "student_id": state["student_id"]},
            "error": "无对话记录",
        }

    llm = ChatOpenAI(
        model=settings.OPENAI_MODEL_NAME,
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_BASE_URL,
        temperature=0.1,
    )

    prompt = build_analysis_prompt(state)
    messages = [SystemMessage(content=prompt["analysis_json"] if False else "")]

    # 重新构建完整提示词
    student_id = state["student_id"]
    full_prompt = f"""你是一位学习行为分析师，请分析以下学生的提问记录。

## 学生信息
- 学生ID: {student_id}
- 最近对话数: {len(conversations)}

## 对话记录
"""
    for i, conv in enumerate(conversations, 1):
        role_label = "提问" if conv.get("role") == "user" else "回答"
        content = conv.get("content", "")[:200]
        topics = conv.get("topics", "")
        full_prompt += f"{i}. [{role_label}] {content}"
        if topics:
            full_prompt += f" (主题: {topics})"
        full_prompt += "\n"

    full_prompt += """
请以 JSON 格式输出分析结果：
{
  "student_id": 数字,
  "total_questions": 数字,
  "top_topics": [{"topic": "主题名", "count": 数字}],
  "question_types": [{"type": "概念理解/应用实践/拓展探索", "percentage": 数字}],
  "engagement_level": "高/中/低",
  "learning_style": "主动探索型/任务驱动型/基础巩固型",
  "summary": "一句话总结该学生的提问倾向",
  "suggestions": ["建议1", "建议2"]
}

只输出 JSON，不要其他内容。"""

    try:
        result = llm.invoke([SystemMessage(content=full_prompt)])
        content = result.content.strip()
        # 清理 markdown 代码块标记
        if content.startswith("```"):
            content = content.split("\n", 1)[1] if "\n" in content else content[3:]
            if content.endswith("```"):
                content = content[:-3]
        content = content.strip()
        return {"analysis_json": json.loads(content), "error": None}
    except json.JSONDecodeError as e:
        logger.error(f"JSON 解析失败: {e}, 原始内容: {content[:200] if 'content' in dir() else 'N/A'}")
        return {"analysis_json": {"error": f"JSON解析失败: {str(e)}"}, "error": str(e)}
    except Exception as e:
        logger.error(f"分析失败: {e}")
        return {"analysis_json": {"error": str(e)}, "error": str(e)}


# ==================== 构建图 ====================

def build_question_analysis_graph():
    """构建提问分析图"""
    graph = StateGraph(QuestionAnalysisState)
    graph.add_node("load_data", load_recent_conversations)
    graph.add_node("analyze", analyze)
    graph.set_entry_point("load_data")
    graph.add_edge("load_data", "analyze")
    graph.add_edge("analyze", END)
    return graph.compile()