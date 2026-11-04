"""
提问分析 API - 分析学生最近20条对话的提问倾向
"""
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()
logger = logging.getLogger(__name__)


class QuestionAnalysisRequest(BaseModel):
    student_id: int
    class_id: int = 0


class QuestionAnalysisResponse(BaseModel):
    success: bool
    student_id: int
    analysis: dict | None = None
    error: str | None = None


@router.post("/analyze", response_model=QuestionAnalysisResponse)
async def analyze_questions(req: QuestionAnalysisRequest):
    """分析学生提问倾向（基于最近20条对话）"""
    try:
        from agents import get_agent_config
        config = get_agent_config("question_analysis")
        graph = config.build_graph_func()

        result = await graph.ainvoke({
            "student_id": req.student_id,
            "class_id": req.class_id,
            "recent_conversations": None,
            "analysis_json": None,
            "error": None,
        })

        return QuestionAnalysisResponse(
            success=result.get("error") is None,
            student_id=req.student_id,
            analysis=result.get("analysis_json"),
            error=result.get("error"),
        )
    except Exception as e:
        logger.error(f"提问分析失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))