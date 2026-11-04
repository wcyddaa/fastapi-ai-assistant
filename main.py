"""
FastAPI 统一入口

根据 AGENT_TYPE 环境变量，从注册表加载对应的 Agent 路由。
只初始化当前 Agent 的依赖，其他 Agent 不加载。
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from core.config import settings
from core.redis import close_redis
from agents import get_agent_config, get_agent_info_list, AGENT_META, AGENT_REGISTRY
from agents.registry import init_agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时：Redis 连接懒加载，无需在此初始化
    yield
    # 关闭时：清理 Redis 连接
    await close_redis()


# 读取当前要启动的 Agent 类型
agent_type = os.getenv("AGENT_TYPE", settings.AGENT_TYPE)

# 初始化所有 Agent（以便所有路由可用）
from agents.registry import init_all_agents
init_all_agents()

# 获取当前 Agent 配置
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== 统一错误处理 ====================

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error", "detail": str(exc)},
    )


# ==================== 条件路由注册 ====================

# 注册所有 Agent 的路由
for agent_config_item in AGENT_REGISTRY.values():
    app.include_router(agent_config_item.router, prefix=agent_config_item.router_prefix)


# ==================== 公共接口 ====================

@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "ok",
        "agent_type": agent_type,
        "agent_name": agent_config.name,
        "agent_description": agent_config.description,
    }


@app.get("/agents")
async def list_agents():
    """列出所有可用的 Agent 类型（基于静态元信息，无需加载依赖）"""
    return {
        "current_agent": agent_type,
        "agents": get_agent_info_list(),
    }


if __name__ == "__main__":
    import uvicorn

    print(f"🚀 启动 {agent_config.name} (AGENT_TYPE={agent_type})")
    print(f"📖 API 文档: http://localhost:8000/docs")
    print(f"🔗 路由前缀: {agent_config.router_prefix}")

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )