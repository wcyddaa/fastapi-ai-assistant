"""统一错误（唯一职责：业务异常 + 兜底，不把内部错误原文发给前端）

- 业务错误：`raise AppError("CODE", "给用户看的话", 400)`
- 未捕获异常：记日志 + 只回一句通用话 + trace_id
- 参数校验错误：FastAPI 已经返回 422，这里只补 code/trace_id
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from core.errors import AppError

logger = logging.getLogger(__name__)

__all__ = ["AppError", "register_exception_handlers"]


def _body(code: str, message: str, trace_id: str, **extra: Any) -> dict[str, Any]:
    # detail 保留给旧前端读取
    return {"code": code, "message": message, "detail": message, "trace_id": trace_id, **extra}


def _trace(request: Request) -> str:
    trace_id = getattr(request.state, "trace_id", None) or uuid.uuid4().hex
    request.state.trace_id = trace_id
    return trace_id


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        trace_id = _trace(request)
        if exc.status_code >= 500:
            logger.error("app_error %s path=%s trace=%s", exc.code, request.url.path, trace_id, exc_info=exc.cause)
        else:
            logger.info("app_error %s path=%s trace=%s", exc.code, request.url.path, trace_id)
        return JSONResponse(status_code=exc.status_code, content=_body(exc.code, exc.message, trace_id))

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        trace_id = _trace(request)
        errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", "invalid")} for e in exc.errors()[:10]]
        return JSONResponse(status_code=422, content=_body("INVALID_ARGUMENT", "请求参数不合法", trace_id, errors=errors))

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        trace_id = _trace(request)
        logger.exception("unhandled path=%s trace=%s", request.url.path, trace_id)
        return JSONResponse(status_code=500, content=_body("INTERNAL_ERROR", "服务内部错误，请提供 trace_id 反馈", trace_id))
