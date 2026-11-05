"""
ChatAgent API 路由

提供通用对话接口。
"""

from fastapi import APIRouter, HTTPException, Query
from typing import Optional, List

from models.schemas import (
    ChatRequest,
    ChatResponse,
    HistoryResponse,
    SessionListResponse,
    DeleteMessageRequest,
    SessionInfo,
    BatchChatRequest,
)
from core import redis as redis_store
from core.config_client import QuotaExceededError
from service.chat_service import get_response
from agents import get_agent_config

router = APIRouter(tags=["chat"])


@router.post("/send", response_model=ChatResponse)
async def send_message(request: ChatRequest):
    try:
        # 必须选择教学班及其问答智能体实例，不再提供通用对话
        if request.class_id is None:
            raise HTTPException(status_code=400, detail="请先选择教学班并选择该班的问答智能体")
        if not request.agent_name:
            raise HTTPException(status_code=400, detail="请选择该教学班的问答智能体实例")

        session_id = request.session_id
        if not session_id:
            session_id = await redis_store.create_session()

        agent_config = get_agent_config("chat")
        result = await get_response(
            agent_type="chat",
            message=request.message,
            session_id=session_id,
            system_prompt=agent_config.system_prompt,
            class_id=request.class_id,
            student_id=request.student_id,
            student_name=request.student_name,
            agent_name=request.agent_name,
        )

        last_id = await redis_store.get_last_message_id(session_id)

        return ChatResponse(
            response=result["response"],
            session_id=session_id,
            message_id=last_id,
            warning=result.get("warning"),
            sources=result.get("sources") or None,
        )
    except HTTPException:
        raise
    except QuotaExceededError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/batch", response_model=List[ChatResponse])
async def send_batch_messages(request: BatchChatRequest):
    try:
        session_id = request.session_id
        if not session_id:
            session_id = await redis_store.create_session()

        agent_config = get_agent_config("chat")
        responses = []

        for message in request.messages:
            if message.role == "user":
                result = await get_response(
                    agent_type="chat",
                    message=message.content,
                    session_id=session_id,
                    system_prompt=agent_config.system_prompt,
                )
                last_id = await redis_store.get_last_message_id(session_id)
                responses.append(ChatResponse(
                    response=result["response"],
                    session_id=session_id,
                    message_id=last_id,
                    warning=result.get("warning"),
                    sources=result.get("sources") or None,
                ))
            elif message.role == "assistant":
                await redis_store.append_message(session_id, message)
            elif message.role == "system":
                # 系统消息作为用户消息记录（简化处理）
                pass

        return responses
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(
    session_id: str,
    limit: Optional[int] = Query(None, ge=1, le=100),
    offset: Optional[int] = Query(0, ge=0),
):
    try:
        messages = await redis_store.get_messages(session_id, limit=limit, offset=offset)
        total_count = await redis_store.get_message_count(session_id)

        return HistoryResponse(
            session_id=session_id,
            messages=messages,
            total_count=total_count,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
):
    try:
        sessions = await redis_store.get_all_sessions(page=page, page_size=page_size)
        total = await redis_store.get_session_count()

        session_info_list = [SessionInfo(**session) for session in sessions]

        return SessionListResponse(
            sessions=session_info_list,
            total=total,
            page=page,
            page_size=page_size,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/message", response_model=dict)
async def delete_message(request: DeleteMessageRequest):
    try:
        success = await redis_store.delete_message(request.session_id, request.message_id)
        if not success:
            raise HTTPException(status_code=404, detail="Message not found")
        return {"success": True, "message": "Message deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/session/{session_id}/info", response_model=SessionInfo)
async def get_session_info(session_id: str):
    try:
        info = await redis_store.get_session_info(session_id)
        if not info:
            raise HTTPException(status_code=404, detail="Session not found")
        return SessionInfo(**info)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/session/{session_id}")
async def delete_session(session_id: str):
    try:
        success = await redis_store.delete_session(session_id)
        if not success:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"success": True, "message": "Session deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))