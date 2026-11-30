"""对话接口（唯一职责：校验请求 → 调 service → 返回）

安全由两层保证，且只在这里写一次：
1. `get_principal`：你是谁（管理员 / 带会话所有者）
2. `redis_store.open_session`：这个会话是不是你的（不是就 404）

`/send` 与 `/batch` 共用 `_run()`，校验与配额口径完全一致。
"""

from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, Query

from api.deps import Principal, assert_student_self, require_admin, require_login
from api.errors import AppError
from agents import get_agent_config
from core import redis as redis_store
from core.config_client import QuotaExceededError
from models.schemas import (
    BatchChatRequest,
    ChatRequest,
    ChatResponse,
    DeleteMessageRequest,
    HistoryResponse,
    SessionInfo,
    SessionListResponse,
)
from service.chat_service import get_response

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


async def _open(principal: Principal, session_id: str, action: str):
    return await redis_store.open_session(
        principal.tenant_id,
        session_id,
        owner_id=principal.owner_id or "",
        is_admin=principal.is_admin,
        action=action,
    )


async def _run(request: ChatRequest, principal: Principal) -> ChatResponse:
    if request.class_id is None:
        raise AppError("CLASS_REQUIRED", "请先选择教学班并选择该班的问答智能体", 400)
    if not request.agent_name:
        raise AppError("AGENT_REQUIRED", "请选择该教学班的问答智能体实例", 400)

    assert_student_self(principal, request.student_id)
    owner_id = str(request.student_id) if request.student_id is not None else (principal.owner_id or "")
    session_id = request.session_id
    if session_id:
        await _open(principal, session_id, "chat")
    else:
        session_id = await redis_store.create_session(principal.tenant_id, request.class_id, owner_id)

    try:
        result = await get_response(
            agent_type="chat",
            message=request.message,
            session_id=session_id,
            system_prompt=get_agent_config("chat").system_prompt,
            class_id=request.class_id,
            student_id=request.student_id,
            student_name=request.student_name,
            agent_name=request.agent_name,
        )
    except QuotaExceededError as e:
        raise AppError("QUOTA_EXCEEDED", str(e), 429) from e
    except ValueError as e:
        raise AppError("INVALID_ARGUMENT", str(e), 400) from e

    return ChatResponse(
        response=result["response"],
        session_id=session_id,
        message_id=await redis_store.get_last_message_id(principal.tenant_id, session_id),
        warning=result.get("warning"),
        sources=result.get("sources") or None,
    )


@router.post("/send", response_model=ChatResponse)
async def send_message(request: ChatRequest, principal: Principal = Depends(require_login)):
    return await _run(request, principal)


@router.post("/batch", response_model=List[ChatResponse])
async def send_batch(request: BatchChatRequest, principal: Principal = Depends(require_login)):
    if request.class_id is None or not request.agent_name:
        raise AppError("CLASS_REQUIRED", "批量接口必须指定 class_id 与 agent_name", 400)

    out: List[ChatResponse] = []
    session_id: Optional[str] = request.session_id
    for message in request.messages:
        if message.role != "user":
            if message.role == "assistant" and session_id:
                await redis_store.append_message(principal.tenant_id, session_id, message)
            continue
        result = await _run(
            ChatRequest(
                message=message.content,
                session_id=session_id,
                class_id=request.class_id,
                agent_name=request.agent_name,
                student_id=request.student_id,
                student_name=request.student_name,
            ),
            principal,
        )
        session_id = result.session_id
        out.append(result)
    return out


@router.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(
    session_id: str,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    principal: Principal = Depends(require_login),
):
    await _open(principal, session_id, "read")
    return HistoryResponse(
        session_id=session_id,
        messages=await redis_store.get_messages(principal.tenant_id, session_id, limit=limit, offset=offset),
        total_count=await redis_store.get_message_count(principal.tenant_id, session_id),
    )


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    class_id: Optional[int] = Query(None),
    principal: Principal = Depends(require_admin),
):
    return SessionListResponse(
        sessions=[SessionInfo(**s) for s in await redis_store.list_sessions(
            principal.tenant_id, page=page, page_size=page_size, class_id=class_id)],
        total=await redis_store.count_sessions(principal.tenant_id, class_id=class_id),
        page=page,
        page_size=page_size,
    )


@router.get("/session/{session_id}/info", response_model=SessionInfo)
async def get_session_info(session_id: str, principal: Principal = Depends(require_login)):
    await _open(principal, session_id, "read")
    info = await redis_store.get_session_info(principal.tenant_id, session_id)
    if not info:
        raise AppError("SESSION_NOT_FOUND", "会话不存在", 404)
    return SessionInfo(**info)


@router.delete("/session/{session_id}")
async def delete_session(session_id: str, principal: Principal = Depends(require_login)):
    await _open(principal, session_id, "delete")
    if not await redis_store.delete_session(principal.tenant_id, session_id):
        raise AppError("SESSION_NOT_FOUND", "会话不存在", 404)
    return {"success": True}


@router.delete("/message")
async def delete_message(request: DeleteMessageRequest, principal: Principal = Depends(require_login)):
    await _open(principal, request.session_id, "delete")
    if not await redis_store.delete_message(principal.tenant_id, request.session_id, request.message_id):
        raise AppError("MESSAGE_NOT_FOUND", "消息不存在", 404)
    return {"success": True}
