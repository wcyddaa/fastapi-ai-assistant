"""统一 API 网关（FastAPI 实现，对应开题材料里的"API 网关层选用 FastAPI"）

前端只认一个地址（网关），由网关按路径前缀转发到各微服务；服务地址全部来自
Nacos 注册表（`core.discovery.service_url`），不再出现 localhost:808x。

路由规则（最长前缀优先）：
  /auth/**                  -> xs-auth
  /users/**, /students/**,
  /api/admin-classes/**     -> xs-user
  /api/classes/**, /api/courses/**           -> xs-course
  /api/textbooks/**, /api/courseware/**      -> xs-book
  /api/homework/**          -> xs-exam
  /api/data/**              -> xs-data
  /api/model-config/**,
  /api/agent-class-config/**,
  /api/quota/**, /api/storage*/**            -> xs-config
  /api/ability/**, /api/question-log/**,
  /api/student-data/**                       -> xs-learning
  /api/notification/**      -> xs-notification
其余（/api/chat/**、/api/student-insight/**、/api/homework/generate 等）由本服务的
业务路由处理，网关不接管。
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from core.discovery import service_url

logger = logging.getLogger(__name__)

router = APIRouter()

# (前缀, 目标服务)；按前缀长度从长到短匹配
ROUTES: List[Tuple[str, str]] = [
    ("/api/agent-class-config", "xs-config"),
    ("/api/admin-classes", "xs-user"),
    ("/api/model-config", "xs-config"),
    ("/api/notification", "xs-notification"),
    ("/api/storage-config", "xs-config"),
    ("/api/storage", "xs-config"),
    ("/api/courseware", "xs-book"),
    ("/api/textbooks", "xs-book"),
    ("/api/question-log", "xs-learning"),
    ("/api/student-data", "xs-learning"),
    ("/api/homework", "xs-exam"),
    ("/api/ability", "xs-learning"),
    ("/api/classes", "xs-course"),
    ("/api/courses", "xs-course"),
    ("/api/quota", "xs-config"),
    ("/api/data", "xs-data"),
    ("/students", "xs-user"),
    ("/users", "xs-user"),
    ("/auth", "xs-auth"),
]
ROUTES.sort(key=lambda item: len(item[0]), reverse=True)

# 这些路径由本服务自己处理，网关放行（正常情况下路由已在前面命中，这里兜底）
SELF_PREFIXES = ("/api/chat", "/api/student-insight", "/readyz", "/health", "/docs", "/openapi.json")

_client: Optional[httpx.AsyncClient] = None

_HOP_HEADERS = {
    "host", "content-length", "connection", "keep-alive", "transfer-encoding",
    "upgrade", "proxy-authenticate", "proxy-authorization", "te", "trailers",
    "accept-encoding",
}


def _client_instance() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0), trust_env=False)
    return _client


async def close_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def resolve(full_path: str) -> Optional[str]:
    path = "/" + full_path.lstrip("/")
    for prefix, service in ROUTES:
        if path == prefix or path.startswith(prefix + "/"):
            return service
    return None


@router.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def gateway(full_path: str, request: Request) -> Response:
    path = "/" + full_path.lstrip("/")

    if path == "/" or any(path == p or path.startswith(p + "/") for p in SELF_PREFIXES):
        return JSONResponse(
            {"code": 404, "message": f"网关未匹配到服务: {path}", "data": None}, status_code=404
        )

    service = resolve(path)
    if service is None:
        return JSONResponse(
            {"code": 404, "message": f"没有为该路径配置后端服务: {path}", "data": None}, status_code=404
        )

    try:
        base = service_url(service).rstrip("/")
    except RuntimeError as e:
        return JSONResponse(
            {"code": 503, "message": f"服务 {service} 暂无可用实例: {e}", "data": None}, status_code=503
        )

    headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_HEADERS}
    body = await request.body()
    url = f"{base}{path}"

    try:
        upstream = await _client_instance().request(
            request.method,
            url,
            params=request.query_params,
            headers=headers,
            content=body,
            follow_redirects=False,
        )
    except httpx.HTTPError as e:
        logger.warning("网关转发失败 %s %s: %s", request.method, url, e)
        return JSONResponse(
            {"code": 502, "message": f"后端服务不可达（{service}）: {e}", "data": None}, status_code=502
        )

    resp_headers = {
        k: v for k, v in upstream.headers.items()
        if k.lower() not in {"content-length", "content-encoding", "transfer-encoding", "connection"}
    }
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers=resp_headers,
        media_type=upstream.headers.get("content-type"),
    )
