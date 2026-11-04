"""
学生洞察 API - 整合提问分析 + 作业数据生成学情报告 / 能力维度评分
"""
import json
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()
logger = logging.getLogger(__name__)


class StudentInsightRequest(BaseModel):
    student_id: int
    class_id: int = 0


class StudentInsightResponse(BaseModel):
    success: bool
    student_id: int
    report: str | None = None
    error: str | None = None


# ==================== 能力维度评分 ====================

class DimensionIn(BaseModel):
    id: int
    name: str
    description: str = ""
    weight: float = 1.0


class QuestionIn(BaseModel):
    question: str = ""
    topics: str = ""


class HomeworkIn(BaseModel):
    title: str = ""
    score: float | None = None
    status: str = ""
    comment: str = ""
    answer: str = ""


class AbilityScoreRequest(BaseModel):
    student_id: int
    class_id: int = 0
    student_name: str = ""
    dimensions: list[DimensionIn]
    questions: list[QuestionIn] = []
    homework: list[HomeworkIn] = []


class DimensionScoreOut(BaseModel):
    dimension_id: int
    score: float
    comment: str


class AbilityScoreResponse(BaseModel):
    success: bool
    scores: list[DimensionScoreOut] = []
    overall: float | None = None
    summary: str | None = None
    source: str = "agent"
    error: str | None = None


def _clean_json(content: str) -> str:
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else content[3:]
        if content.endswith("```"):
            content = content[:-3]
    content = content.strip()
    start = content.find("{")
    end = content.rfind("}")
    if start >= 0 and end > start:
        content = content[start:end + 1]
    return content


def _build_score_prompt(req: AbilityScoreRequest) -> str:
    """把作业、提问与维度定义整理为评分提示词"""
    question_lines = []
    for q in req.questions[:40]:
        text = (q.question or "").strip().replace("\n", " ")[:200]
        topics = f"（主题：{q.topics}）" if q.topics else ""
        question_lines.append(f"- {text}{topics}")

    homework_lines = []
    for hw in req.homework[:20]:
        score_text = f"{hw.score:g}分" if hw.score is not None else "未评分"
        line = f"- 《{hw.title}》 状态：{hw.status or '未知'}，得分：{score_text}"
        if hw.comment:
            line += f"，教师评语：{hw.comment[:120]}"
        if hw.answer:
            line += f"，作答摘要：{hw.answer[:300]}"
        homework_lines.append(line)

    dimension_lines = [
        f"- id={d.id} 名称：{d.name}，权重：{d.weight}，说明：{d.description or '无'}"
        for d in req.dimensions
    ]

    return f"""你是一位教学能力评估智能体。请依据下面这名学生在本教学班的真实作业与提问数据，
对教师设定的每一个能力维度进行 0-100 分的量化评分，并给出针对性评语。

## 学生
- 姓名：{req.student_name or '未提供'}
- 学生ID：{req.student_id}
- 教学班ID：{req.class_id}

## 教师设置的能力维度（必须逐一评分）
{chr(10).join(dimension_lines)}

## 作业记录（共 {len(req.homework)} 份）
{chr(10).join(homework_lines) if homework_lines else '暂无作业记录'}

## 提问记录（共 {len(req.questions)} 条）
{chr(10).join(question_lines) if question_lines else '暂无提问记录'}

## 评分要求
1. 每个维度输出 0-100 的分数，分数必须有数据依据，不要所有维度都给相同分数。
2. 作业成绩是主要依据；提问数量、提问主题与提问深度作为学习投入度与理解深度的辅助依据。
3. 如果某个维度缺少直接数据，请结合相邻维度与整体表现谨慎推断，并在评语中说明依据有限。
4. 评语控制在 40 字以内，具体、可执行，避免空话。
5. 综合评语控制在 120 字以内，概括优势、短板与下一步建议。

只输出 JSON，不要任何额外文字，格式如下：
{{
  "scores": [{{"dimension_id": 维度id, "score": 分数, "comment": "维度评语"}}],
  "overall": 加权综合分,
  "summary": "综合评语"
}}"""


@router.post("/score", response_model=AbilityScoreResponse)
async def score_ability(req: AbilityScoreRequest):
    """按教师设置的维度，基于作业与提问数据生成能力评分"""
    if not req.dimensions:
        return AbilityScoreResponse(success=False, error="该教学班尚未设置能力维度")

    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_openai import ChatOpenAI
        from core.config import settings

        llm = ChatOpenAI(
            model=settings.OPENAI_MODEL_NAME,
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
            temperature=0.2,
        )
        prompt = _build_score_prompt(req)
        result = llm.invoke([
            SystemMessage(content="你是严谨的教学能力评估智能体，只输出合法 JSON。"),
            HumanMessage(content=prompt),
        ])
        data = json.loads(_clean_json(result.content))
    except Exception as e:
        logger.error(f"能力评分失败: {e}")
        return AbilityScoreResponse(success=False, error=str(e))

    dim_map = {d.id: d for d in req.dimensions}
    scores: list[DimensionScoreOut] = []
    for item in data.get("scores", []):
        try:
            dim_id = int(item.get("dimension_id"))
            score = max(0.0, min(100.0, float(item.get("score", 0))))
        except (TypeError, ValueError):
            continue
        if dim_id not in dim_map:
            continue
        scores.append(DimensionScoreOut(
            dimension_id=dim_id,
            score=round(score, 2),
            comment=str(item.get("comment", "")).strip(),
        ))

    if not scores:
        return AbilityScoreResponse(success=False, error="智能体未返回有效的维度评分")

    weights = {d.id: (d.weight if d.weight and d.weight > 0 else 1.0) for d in req.dimensions}
    total_weight = sum(weights.get(s.dimension_id, 1.0) for s in scores)
    overall = (
        sum(s.score * weights.get(s.dimension_id, 1.0) for s in scores) / total_weight
        if total_weight
        else 0.0
    )

    return AbilityScoreResponse(
        success=True,
        scores=scores,
        overall=round(overall, 2),
        summary=str(data.get("summary", "")).strip(),
        source="agent",
    )


@router.post("/report", response_model=StudentInsightResponse)
async def get_student_report(req: StudentInsightRequest):
    """获取学生综合学情报告（整合提问分析+能力图谱+作业数据）"""
    try:
        from agents import get_agent_config
        config = get_agent_config("student_insight")
        graph = config.build_graph_func()

        result = await graph.ainvoke({
            "student_id": req.student_id,
            "class_id": req.class_id,
            "ability_data": None,
            "question_analysis": None,
            "homework_data": None,
            "recent_conversations": None,
            "report_markdown": None,
            "error": None,
        })

        return StudentInsightResponse(
            success=result.get("error") is None,
            student_id=req.student_id,
            report=result.get("report_markdown"),
            error=result.get("error"),
        )
    except Exception as e:
        logger.error(f"学情报告生成失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))