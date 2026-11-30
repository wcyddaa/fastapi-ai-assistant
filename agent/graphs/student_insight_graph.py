"""
学生洞察智能体 - 整合提问分析 + 作业数据生成学情报告

数据来源：
1. 提问分析：从 question_analysis 智能体获取（基于 Redis 最近20条对话）
2. 能力图谱：从 xs-learning 获取
3. 作业数据：从 xs-exam 获取
"""
import json
import logging
from typing import TypedDict

import httpx
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from core.config import settings
from core.discovery import service_url
from core.conversation_store import get_recent_conversations

logger = logging.getLogger(__name__)


# ==================== State ====================

class StudentInsightState(TypedDict):
    student_id: int
    class_id: int
    # 数据源
    ability_data: dict | None
    question_analysis: dict | None
    homework_data: list | None
    recent_conversations: list | None
    # 结果
    report_markdown: str | None
    error: str | None


# ==================== 数据加载节点 ====================

async def load_ability_data(state: StudentInsightState) -> dict:
    """从 xs-learning 加载能力图谱数据"""
    student_id = state["student_id"]
    class_id = state.get("class_id", 0)
    url = f"{service_url('xs-learning')}/api/student-data/{student_id}/full"
    params = {"classId": class_id} if class_id else {}
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            body = resp.json()
            if body.get("code") == 200:
                return {"ability_data": body.get("data")}
    except Exception as e:
        logger.error(f"加载能力数据失败: {e}")
    return {"ability_data": None}


async def load_homework_data(state: StudentInsightState) -> dict:
    """从 xs-exam 加载作业数据"""
    student_id = state["student_id"]
    class_id = state.get("class_id", 0)
    url = f"{service_url('xs-exam')}/api/homework/students"
    params = {"studentId": student_id}
    if class_id:
        params["classId"] = class_id
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            body = resp.json()
            if body.get("code") == 200:
                return {"homework_data": body.get("data", [])}
    except Exception as e:
        logger.error(f"加载作业数据失败: {e}")
    return {"homework_data": []}


async def load_question_analysis(state: StudentInsightState) -> dict:
    """调用提问分析智能体获取分析结果"""
    student_id = state["student_id"]
    class_id = state.get("class_id", 0)

    try:
        # 直接调用内部方法获取分析结果
        from agent.graphs.question_analysis_graph import build_question_analysis_graph
        graph = build_question_analysis_graph()
        result = await graph.ainvoke({
            "student_id": student_id,
            "class_id": class_id,
            "recent_conversations": None,
            "analysis_json": None,
            "error": None,
        })
        analysis = result.get("analysis_json")
        conversations = result.get("recent_conversations")
        return {
            "question_analysis": analysis,
            "recent_conversations": conversations,
        }
    except Exception as e:
        logger.error(f"提问分析失败: {e}")
        return {"question_analysis": {"error": str(e)}, "recent_conversations": []}


# ==================== 报告生成节点 ====================

def _build_report_prompt(state: StudentInsightState) -> str:
    """构建学情报告提示词"""
    ability_data = state.get("ability_data") or {}
    question_analysis = state.get("question_analysis") or {}
    homework_data = state.get("homework_data") or []
    conversations = state.get("recent_conversations") or []

    student_id = state["student_id"]
    class_id = state.get("class_id", 0)

    prompt = f"""你是一位教育分析师，请根据以下学生数据生成一份综合学情报告。

## 学生信息
- 学生ID: {student_id}
- 教学班ID: {class_id}

---

## 1. 提问分析（基于最近{len(conversations)}条对话）
"""
    if question_analysis and not question_analysis.get("error"):
        prompt += f"""
- 总提问数: {question_analysis.get('total_questions', 0)}
- 学习投入度: {question_analysis.get('engagement_level', '未知')}
- 学习风格: {question_analysis.get('learning_style', '未知')}
- 总结: {question_analysis.get('summary', '无')}

### 主题分布
"""
        for t in question_analysis.get("top_topics", []):
            prompt += f"- {t.get('topic', '未知')}: {t.get('count', 0)}次\n"

        prompt += "\n### 提问类型\n"
        for qt in question_analysis.get("question_types", []):
            prompt += f"- {qt.get('type', '未知')}: {qt.get('percentage', 0)}%\n"

        prompt += "\n### 改进建议\n"
        for s in question_analysis.get("suggestions", []):
            prompt += f"- {s}\n"
    else:
        prompt += "暂无提问分析数据\n"

    prompt += f"""
---

## 2. 能力图谱
"""
    abilities = ability_data.get("abilities", [])
    overall = ability_data.get("overallMastery", 0)
    prompt += f"- 综合掌握度: {overall}%\n"
    if abilities:
        for a in abilities:
            prompt += f"- 维度ID={a.get('dimensionId')}: 掌握度={a.get('masteryLevel')}%, 证据数={a.get('evidenceCount')}\n"
    else:
        prompt += "暂无能力数据\n"

    prompt += f"""
---

## 3. 作业数据（共{len(homework_data)}条）
"""
    if homework_data:
        for hw in homework_data[:10]:
            status = hw.get("status", "未知")
            score = hw.get("score", "未评分")
            hw_name = hw.get("homeworkName", hw.get("templateName", "未知"))
            prompt += f"- {hw_name}: 状态={status}, 分数={score}"
            if hw.get("comment"):
                prompt += f", 评语={hw.get('comment')}"
            prompt += "\n"
    else:
        prompt += "暂无作业数据\n"

    prompt += """
---

请生成一份 Markdown 格式的学情报告，包含以下部分：
1. **学习概况**：总体评价学生的学习状态
2. **提问行为分析**：基于提问数据的深度分析
3. **能力评估**：各维度掌握情况分析
4. **作业表现**：作业完成情况和成绩分析
5. **综合建议**：结合提问、能力、作业三方面给出具体改进建议
6. **下一步计划**：推荐的学习路径

报告应简洁、专业、有针对性，约 800-1500 字。"""
    return prompt


def _generate_report(state: StudentInsightState) -> dict:
    """生成学情报告"""
    llm = ChatOpenAI(
        model=settings.OPENAI_MODEL_NAME,
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_BASE_URL,
        temperature=0.3,
    )

    prompt = _build_report_prompt(state)
    try:
        result = llm.invoke([SystemMessage(content=prompt)])
        return {"report_markdown": result.content, "error": None}
    except Exception as e:
        logger.error(f"报告生成失败: {e}")
        return {"report_markdown": f"# 报告生成失败\n\n错误: {e}", "error": str(e)}


# ==================== 构建图 ====================

def build_student_insight_graph():
    """构建学生洞察图 - 整合提问分析 + 作业数据"""
    graph = StateGraph(StudentInsightState)

    # 数据加载节点（并行执行）
    graph.add_node("load_ability", load_ability_data)
    graph.add_node("load_homework", load_homework_data)
    graph.add_node("load_question_analysis", load_question_analysis)

    # 合并节点（等待所有数据加载完成）
    graph.add_node("merge", lambda s: s)

    # 报告生成
    graph.add_node("generate_report", _generate_report)

    # 边
    graph.set_entry_point("load_ability")
    graph.add_edge("load_ability", "load_homework")
    graph.add_edge("load_homework", "load_question_analysis")
    graph.add_edge("load_question_analysis", "merge")
    graph.add_edge("merge", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile()