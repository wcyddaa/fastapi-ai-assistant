"""多智能体编排 API（Supervisor）

对外暴露三条入口，全部走同一张 Supervisor 图：
  POST /api/agent/route     —— 统一入口：自动识别意图（答疑/批改/路径/评估）
  POST /api/agent/grading   —— 指定走批改子流程（作业批改闭环）
  POST /api/agent/path      —— 指定走学习路径子流程
  GET  /api/agent/stream    —— SSE：节点进度 + 分段回答（替代一次性返回）

与旧接口的关系：
  /api/chat/send（单 Agent 答疑）继续保留，Supervisor 是它的超集；
  批改/路径此前只能靠 Java 侧人工流程，现在有了 AI 实现。
"""

from __future__ import annotations

import asyncio
import json
import logging
from core import metrics as app_metrics
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from api.deps import Principal, require_login
from agent.graphs.supervisor_graph import build_supervisor_graph

logger = logging.getLogger(__name__)

router = APIRouter(tags=["multi-agent"])


# ==================== 请求模型 ====================

class RouteRequest(BaseModel):
    message: str = Field(description="学生/教师的一句话请求")
    class_id: int = Field(description="教学班 ID（检索与证据范围）")
    student_name: str = ""
    force_intent: Optional[str] = Field(default=None, description="可选：qa/grading/path/assessment")


class GradingQuestion(BaseModel):
    stem: str = ""
    answer: str = ""
    reference: str = ""
    max_score: float = 10
    knowledge_points: List[str] = Field(default_factory=list)


class GradingRequest(BaseModel):
    class_id: int = 0
    student_id: Optional[int] = None
    student_homework_id: Optional[int] = Field(default=None, description="学生作业提交ID；给了才会落库")
    persist: bool = True
    questions: List[GradingQuestion] = Field(default_factory=list)


class PathRequest(BaseModel):
    class_id: int = 0
    weak_points: List[str] = Field(default_factory=list)
    dimensions: List[Dict[str, Any]] = Field(default_factory=list)


# ==================== 内部执行 ====================

def _graph():
    return build_supervisor_graph()


async def _persist_grading(student_homework_id: int, class_id: int, student_id, result: Dict[str, Any]) -> Dict[str, Any]:
    """把批改结果回写 xs-exam（幂等覆盖，同一份作业只留一条）"""
    import httpx

    from core.discovery import service_url

    grading = result.get("grading") or {}
    body = {
        "studentHomeworkId": student_homework_id,
        "classId": class_id or None,
        "studentId": student_id,
        "totalScore": grading.get("total_score"),
        "maxScore": grading.get("max_score"),
        "summary": grading.get("summary"),
        "model": "supervisor-grading",
        "degraded": result.get("degraded") or [],
        "items": [
            {
                "index": item.get("index"),
                "score": item.get("score"),
                "maxScore": item.get("max_score"),
                "correct": item.get("correct"),
                "errorTags": item.get("error_tags"),
                "knowledgePoints": item.get("knowledge_points"),
                "comment": item.get("comment"),
            }
            for item in (grading.get("items") or [])
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=20.0, trust_env=False) as client:
            resp = await client.post(f"{service_url('xs-exam')}/api/homework/ai-grading", json=body)
            if resp.status_code != 200:
                return {"persisted": False, "error": f"HTTP {resp.status_code}"}
            return {"persisted": True, "gradingId": (resp.json().get("data") or {}).get("gradingId")}
    except Exception as e:  # noqa: BLE001
        logger.warning("批改回写失败: %s", e)
        return {"persisted": False, "error": str(e)}




async def _writeback_evidence(class_id: int, student_id, result: Dict[str, Any]) -> Dict[str, Any]:
    """把批改结果回写 xs-learning 的能力证据（source_type=quiz），供能力评估使用"""
    import httpx

    from core.discovery import service_url

    grading = result.get("grading") or {}
    items = grading.get("items") or []
    if not student_id or not items:
        return {"written": 0, "reason": "missing_student_or_items"}

    payload = {
        "classId": class_id or None,
        "studentId": student_id,
        "sourceType": "quiz",
        "items": [
            {
                "knowledgePoints": item.get("knowledge_points") or [],
                "score": item.get("score"),
                "maxScore": item.get("max_score"),
                "errorTags": item.get("error_tags") or [],
                "comment": item.get("comment") or "",
            }
            for item in items
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
            resp = await client.post(f"{service_url('xs-learning')}/api/ability/evidence", json=payload)
            if resp.status_code != 200:
                return {"written": 0, "error": f"HTTP {resp.status_code}"}
            return {"written": (resp.json().get("data") or {}).get("written", 0)}
    except Exception as e:  # noqa: BLE001
        logger.warning("证据回写失败: %s", e)
        return {"written": 0, "error": str(e)}

async def _run(payload: Dict[str, Any], message: str) -> Dict[str, Any]:
    state = {
        "messages": [HumanMessage(content=message)],
        "class_id": int(payload.get("class_id") or 0),
        "student_name": payload.get("student_name") or "",
        "input_payload": payload,
    }
    result = await _graph().ainvoke(state)
    for reason in (result.get("degraded") or []):
        app_metrics.observe_degraded(str(reason))
    return {
        "intent": result.get("intent"),
        "answer": result.get("answer") or "",
        "citations": result.get("citations") or [],
        "critique": result.get("critique") or {},
        "promptVersion": result.get("prompt_version") or "",
        "rerankSource": result.get("rerank_source") or "",
        "rewrittenQuery": result.get("rewritten_query") or "",
        "grading": result.get("grading") or None,
        "path": result.get("path") or None,
        "degraded": result.get("degraded") or [],
    }


# ==================== 路由 ====================

@router.post("/route")
async def route(req: RouteRequest, principal: Principal = Depends(require_login)) -> Dict[str, Any]:
    """统一入口：由编排层决定走答疑 / 批改 / 学习路径 / 能力评估"""
    payload = {"class_id": req.class_id, "student_name": req.student_name}
    if req.force_intent:
        payload["force_intent"] = req.force_intent
    logger.info("agent.route tenant=%s class=%s intent_hint=%s", principal.tenant_id, req.class_id, req.force_intent)
    return await _run(payload, req.message)


@router.post("/grading")
async def grading(req: GradingRequest, principal: Principal = Depends(require_login)) -> Dict[str, Any]:
    """作业批改闭环：逐题得分 + 错因标签 + 知识点 + 讲评建议"""
    payload = {
        "class_id": req.class_id,
        "questions": [q.model_dump() for q in req.questions],
    }
    result = await _run(payload, "批改这次作业并给出讲评建议")
    if req.persist and req.student_homework_id:
        result["persistence"] = await _persist_grading(
            req.student_homework_id, req.class_id, req.student_id, result
        )
        result["evidence"] = await _writeback_evidence(req.class_id, req.student_id, result)
    return result


@router.post("/path")
async def learning_path(req: PathRequest, principal: Principal = Depends(require_login)) -> Dict[str, Any]:
    """学习路径：薄弱点 → 知识点 → 章节 → 练习"""
    payload = {"class_id": req.class_id, "weak_points": req.weak_points, "dimensions": req.dimensions}
    return await _run(payload, "根据我当前薄弱点安排学习路径")


@router.get("/stream")
async def stream(message: str, class_id: int = 0, principal: Principal = Depends(require_login)) -> StreamingResponse:
    """SSE：先推节点进度，再分段推回答，最后给出引用与自检结论"""
    payload = {"class_id": class_id}

    async def event_stream() -> AsyncIterator[str]:
        yield _sse("plan", {"message": "开始规划", "intent_hint": "auto"})
        result = await _run(payload, message)
        yield _sse("intent", {"intent": result.get("intent"), "citations": len(result.get("citations") or [])})
        answer = result.get("answer") or ""
        for start in range(0, len(answer), 40):
            yield _sse("token", {"delta": answer[start:start + 40]})
            await asyncio.sleep(0.02)
        yield _sse("critique", result.get("critique") or {})
        yield _sse("degraded", {"items": result.get("degraded") or []})
        yield _sse("done", {"citations": result.get("citations") or []})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class FeedbackRequest(BaseModel):
    message: str = ""
    answer: str = ""
    rating: int = Field(description="1=有帮助，-1=没帮助")
    citationIds: List[int] = Field(default_factory=list)
    classId: int = 0
    comment: str = ""


@router.post("/feedback")
async def feedback(req: FeedbackRequest, principal: Principal = Depends(require_login)) -> Dict[str, Any]:
    """R13：把 bad case 收进反馈池（后续人工标注进评测集）"""
    import httpx

    from core.discovery import service_url

    payload = {
        "message": req.message,
        "answer": req.answer,
        "rating": req.rating,
        "citationIds": req.citationIds,
        "classId": req.classId,
        "comment": req.comment,
        "tenantId": str(principal.tenant_id),
    }
    try:
        async with httpx.AsyncClient(timeout=10.0, trust_env=False) as client:
            resp = await client.post(f"{service_url('xs-book')}/api/textbooks/feedback", json=payload)
            return {"stored": resp.status_code == 200, "status": resp.status_code}
    except Exception as e:  # noqa: BLE001
        logger.warning("反馈写入失败: %s", e)
        return {"stored": False, "error": str(e)}

@router.get("/capabilities")
async def capabilities() -> Dict[str, Any]:
    """编排层能力清单（前端可据此渲染入口）"""
    return {
        "agents": {
            "chat": "单轮答疑（旧接口 /api/chat/send）",
            "supervisor": "多智能体编排（本组接口）",
        },
        "intents": ["qa", "grading", "path", "assessment"],
        "features": ["教学班范围检索", "引用页码", "自检脱敏", "批改归因", "学习路径", "SSE 进度"],
    }
