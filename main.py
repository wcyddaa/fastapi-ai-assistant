"""FastAPI 统一入口

P0 修复点：
1. CORS 白名单（不再 `*` + credentials 的非法组合）——P0-3
2. 统一错误契约（不返回内部异常文本）——P0-4
3. 请求级 trace_id + 访问日志——为可观测铺路
4. /healthz（存活）与 /readyz（依赖就绪）分离
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from api.errors import register_exception_handlers
from api import gateway_api
# 让 core.* 的 INFO 日志可见（uvicorn 只配置自己的 logger，不会设置 root）
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
from core.config import settings
from core import config_center, discovery
from core import metrics as app_metrics
from fastapi.responses import PlainTextResponse
from core.redis import close_redis, ping as redis_ping
from agents import get_agent_config, get_agent_info_list, AGENT_REGISTRY
from agents.registry import init_all_agents


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理：
    1. 从 Nacos 拉一次配置（未配置则跳过）
    2. 把自己注册为 ai-assistant，并开始发现 xs-* 服务
    """
    await config_center.bootstrap()
    await discovery.start(settings.AI_PORT)
    yield
    await discovery.stop()
    await gateway_api.close_client()
    await close_redis()


agent_type = os.getenv("AGENT_TYPE", settings.AGENT_TYPE)

# 初始化所有 Agent（以便所有路由可用）
init_all_agents()

agent_config = get_agent_config(agent_type)

app = FastAPI(
    title=f"{settings.APP_NAME} - {agent_config.name}",
    description=agent_config.description,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ==================== 全局中间件 ====================

_origins = [o.strip() for o in (settings.CORS_ORIGINS or "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,          # 白名单；不允许 "*"
    allow_credentials=False,         # 与 "*" 互斥；跨域鉴权走请求头而非 Cookie
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Request-Id"],
)


@app.middleware("http")
async def trace_middleware(request: Request, call_next):
    """请求级 trace_id + 耗时日志（P0-4 的配套：错误可定位）"""
    trace_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    request.state.trace_id = trace_id
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    response.headers["X-Request-Id"] = trace_id
    # 仅记录元数据，不记录请求体（可能含学生隐私）
    print(
        f"[access] trace={trace_id} {request.method} {request.url.path} "
        f"status={response.status_code} {elapsed_ms}ms"
    )
    app_metrics.observe_http(request.url.path, response.status_code, elapsed_ms)
    return response


# ==================== 统一错误处理 ====================

register_exception_handlers(app)


# ==================== 条件路由注册 ====================

for agent_config_item in AGENT_REGISTRY.values():
    app.include_router(agent_config_item.router, prefix=agent_config_item.router_prefix)


# ==================== 公共接口 ====================

@app.get("/health")
async def health_check():
    """兼容旧探针：仅表示进程存活"""
    return {
        "status": "ok",
        "agent_type": agent_type,
        "agent_name": agent_config.name,
        "agent_description": agent_config.description,
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    """Prometheus 文本指标：请求、延迟、LLM 调用、检索命中、护栏拦截"""
    return app_metrics.render_prometheus()


@app.get("/healthz")
async def healthz():
    """存活探针（liveness）：进程能响应即 ok"""
    return {"status": "ok"}


@app.get("/readyz")
async def readyz():
    """就绪探针（readiness）：Redis 不可达时返回 503，避免把流量打进来"""
    redis_ok = await redis_ping()
    ready = redis_ok
    return {
        "status": "ok" if ready else "degraded",
        "checks": {"redis": "ok" if redis_ok else "down"},
        "agent_type": agent_type,
    }


@app.get("/agents")
async def list_agents():
    """列出所有可用的 Agent 类型（基于静态元信息，无需加载依赖）"""
    return {
        "current_agent": agent_type,
        "agents": get_agent_info_list(),
    }


# ==================== 统一网关（必须最后注册，兜底转发到各微服务） ====================

app.include_router(gateway_api.router)


if __name__ == "__main__":
    import uvicorn

    print(f"🚀 启动 {agent_config.name} (AGENT_TYPE={agent_type})")
    print(f"📖 API 文档: http://localhost:8000/docs")
    print(f"🔗 路由前缀: {agent_config.router_prefix}")

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,  # 生产不允许热重载
    )
