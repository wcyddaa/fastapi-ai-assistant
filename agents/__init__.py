"""Agent 注册表"""

from fastapi import APIRouter


# ==================== 静态元信息（不依赖任何导入，轻量） ====================

AGENT_META: dict[str, dict] = {
    "chat": {
        "name": "chat",
        "description": "通用对话助手 - 回答教材相关的问题",
        "prefix": "/api/chat",
    },
    "homework": {
        "name": "homework",
        "description": "作业生成助手 - 单智能体结构化输出，同时生成内容介绍和 Markdown 文件",
        "prefix": "/api/homework",
    },
    "student_insight": {
        "name": "student_insight",
        "description": "学生洞察助手 - 基于提问分析+作业数据生成学情报告",
        "prefix": "/api/student-insight",
    },
    "question_analysis": {
        "name": "question_analysis",
        "description": "提问分析助手 - 分析学生最近20条对话的提问倾向",
        "prefix": "/api/question-analysis",
    },
    "supervisor": {
        "name": "supervisor",
        "description": "多智能体编排 - 意图识别 + 教学班范围检索 + 引用作答 + 作业批改 + 学习路径 + 自检",
        "prefix": "/api/agent",
    },    "knowledge_graph": {
        "name": "knowledge_graph",
        "description": "知识图谱助手 - 从课件、学生提问与作业错误中抽取知识点与关系",
        "prefix": "/api/knowledge-graph",
    },
}


class AgentConfig:
    """Agent 注册配置"""

    def __init__(
        self,
        name: str,
        description: str,
        router: APIRouter,
        router_prefix: str,
        build_graph_func,
        tools: list,
        system_prompt: str,
    ):
        self.name = name
        self.description = description
        self.router = router
        self.router_prefix = router_prefix
        self.build_graph_func = build_graph_func
        self.tools = tools
        self.system_prompt = system_prompt


# 全局注册表（运行时填充，只存当前进程启动的 Agent）
AGENT_REGISTRY: dict[str, AgentConfig] = {}


def register_agent(config: AgentConfig):
    """注册 Agent"""
    AGENT_REGISTRY[config.name] = config


def get_agent_config(agent_type: str) -> AgentConfig:
    """获取当前 Agent 配置"""
    if agent_type not in AGENT_REGISTRY:
        raise ValueError(
            f"Agent '{agent_type}' 未注册。"
            f"当前进程启动了 {list(AGENT_REGISTRY.keys())}，"
            f"请检查 AGENT_TYPE 环境变量"
        )
    return AGENT_REGISTRY[agent_type]


def get_agent_info_list() -> list[dict]:
    """获取所有可用的 Agent 类型（基于静态元信息）"""
    return list(AGENT_META.values())