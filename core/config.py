import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings
from typing import Optional

# 加载 .env 文件
load_dotenv()


class Settings(BaseSettings):
    """应用配置类 - 使用 Pydantic"""

    # ========== 基础配置 ==========
    APP_NAME: str = "FastAPI AI Assistant"
    DEBUG: bool = False
    API_V1_STR: str = "/api"
    AGENT_TYPE: str = "chat"  # 当前启动的 Agent 类型

    # ========== AI 模型配置（通义千问） ==========
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    OPENAI_MODEL_NAME: str = "qwen-plus"
    OPENAI_TEMPERATURE: float = 0.3

    # ========== Redis 配置 ==========
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: Optional[str] = None
    REDIS_SESSION_TTL: int = 86400  # 会话过期时间（秒），默认24小时

    # ========== 会话配置 ==========
    MAX_HISTORY_LENGTH: int = 50
    # 历史上下文 token 预算（P1-5：按预算裁剪，而不是无限追加）
    HISTORY_TOKEN_BUDGET: int = 3000

    # ========== RAG 检索参数 ==========
    # 检索模式：dense=纯向量；hybrid=向量+关键词 RRF（默认）；keyword=纯 BM25
    RAG_MODE: str = "hybrid"
    # 单次检索保留的证据条数
    RAG_TOP_K: int = 6
    # 证据 token 预算（R10）：超出即裁剪，避免顶满上下文
    RAG_EVIDENCE_TOKEN_BUDGET: int = 2600

    # ========== 安全与鉴权 ==========
    # 管理密钥：非空时才开放「会话列表 / 跨人删除」等管理接口
    ADMIN_API_KEY: str = ""
    # 默认租户（星枢单租户部署固定为 1；多租户上线后由鉴权结果覆盖）
    TENANT_DEFAULT_ID: int = 1
    # CORS 白名单（逗号分隔）；禁止使用 "*" 搭配 allow_credentials
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    # 作业导出目录（下载文件名必须校验，防目录穿越）
    EXPORT_DIR: str = "exports"

    # ========== 配置中心 Nacos（留空=不启用；环境变量 > Nacos > 本地） ==========
    NACOS_SERVER: str = ""
    NACOS_NAMESPACE: str = ""
    NACOS_GROUP: str = "DEFAULT_GROUP"
    NACOS_DATA_ID: str = "fastapi-ai-assistant.json"
    NACOS_USERNAME: str = ""
    NACOS_PASSWORD: str = ""
    NACOS_TIMEOUT_SECONDS: float = 3.0
    # 服务自身注册到 Nacos 用的 IP（本机部署 127.0.0.1；多机改成内网 IP）
    SERVICE_IP: str = "127.0.0.1"
    # 本服务端口（注册为 ai-assistant，供 Java 侧用 http://ai-assistant 调用）
    AI_PORT: int = 8000
    # Nacos 开启鉴权时的 accessToken（可留空）
    NACOS_ACCESS_TOKEN: str = ""
    # Nacos 3.x 发布配置所需的服务端身份（1.x/2.x 可留空）
    NACOS_SERVER_IDENTITY_KEY: str = ""
    NACOS_SERVER_IDENTITY_VALUE: str = ""

    # ========== xs-auth 认证服务（令牌核验） ==========
    XS_AUTH_BASE_URL: str = "http://localhost:8081"

    # ========== xs-config 配置服务地址 ==========
    XS_USER_BASE_URL: str = "http://localhost:8080"
    XS_CONFIG_BASE_URL: str = "http://localhost:8086"
    # 内部服务令牌（调用 xs-config 内部接口时携带）
    XS_INTERNAL_TOKEN: str = "xingshu-internal-2026"

    # 向量模型密钥不落环境变量，统一由 xs-config 内部接口提供

    # ========== xs-data 数据服务配置（RAG 检索） ==========
    XS_DATA_BASE_URL: str = "http://localhost:8083"

    # ========== xs-course 课程服务配置 ==========
    XS_COURSE_BASE_URL: str = "http://localhost:8082"

    # ========== xs-learning 学习服务配置 ==========
    XS_LEARNING_BASE_URL: str = "http://localhost:8087"

    # ========== xs-exam 作业服务配置 ==========
    XS_EXAM_BASE_URL: str = "http://localhost:8084"

    # ========== xs-data 数据统计服务 ==========
    XS_DATASVC_BASE_URL: str = "http://localhost:8085"

    # ========== xs-notification 通知服务 ==========
    XS_NOTIFICATION_BASE_URL: str = "http://localhost:8088"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# 创建全局配置实例
settings = Settings()