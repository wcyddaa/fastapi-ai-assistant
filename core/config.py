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

    # ========== xs-config 配置服务地址 ==========
    XS_CONFIG_BASE_URL: str = "http://localhost:8086"
    # 内部服务令牌（调用 xs-config 内部接口时携带）
    XS_INTERNAL_TOKEN: str = "xingshu-internal-2026"

    # ========== 向量模型配置（xs-config 不可用时的回退） ==========
    XINGSHU_EMBEDDING_API_KEY: str = ""

    # ========== xs-data 数据服务配置（RAG 检索） ==========
    XS_DATA_BASE_URL: str = "http://localhost:8083"

    # ========== xs-course 课程服务配置 ==========
    XS_COURSE_BASE_URL: str = "http://localhost:8082"

    # ========== xs-learning 学习服务配置 ==========
    XS_LEARNING_BASE_URL: str = "http://localhost:8087"

    # ========== xs-exam 作业服务配置 ==========
    XS_EXAM_BASE_URL: str = "http://localhost:8084"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# 创建全局配置实例
settings = Settings()