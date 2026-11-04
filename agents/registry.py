"""
Agent 注册表 - 按需初始化 Agent 配置

每个 Agent 的导入放在对应的 init 函数内部，实现「用哪个才加载哪个」。
"""

from agents import AGENT_REGISTRY, AgentConfig, register_agent


# ==================== ChatAgent ====================

def _init_chat_agent():
    """初始化 ChatAgent（延迟导入，仅初始化 ChatAgent 时触发）"""
    from agent.tools import get_current_time, calculate, search_knowledge_base, web_search
    from agent.graphs.chat_graph import build_chat_graph
    from api.chat_api import router as chat_router

    config = AgentConfig(
        name="chat",
        description="通用对话助手 - 回答教材相关的问题，支持联网搜索",
        router=chat_router,
        router_prefix="/api/chat",
        build_graph_func=build_chat_graph,
        tools=[get_current_time, calculate, search_knowledge_base, web_search],
        system_prompt=(
            "你是江苏大学AI通识课助教。\n"
            "你拥有以下能力：\n"
            "1. 教材知识库检索工具（search_knowledge_base）：当用户询问与教材内容相关的问题时，"
            "请主动使用此工具检索相关教材内容，并基于检索结果回答用户的问题。"
            "检索结果会包含教材名称和页码，回答时请引用具体位置。\n"
            "2. 联网搜索工具（web_search）：当用户询问教材外的实时信息、最新资讯时，"
            "请使用此工具进行联网搜索。\n"
            "重要规则：\n"
            "- 如果教材检索结果为空，请不要说'未检测到教材'或'没有找到教材'，直接基于通用知识回答\n"
            "- 回答应简洁、准确、有参考价值。"
        ),
    )
    register_agent(config)


# ==================== HomeworkAgent ====================

def _init_homework_agent():
    """
    初始化 HomeworkAgent

    单智能体 + 结构化输出：
    使用 with_structured_output 在一次调用中同时生成：
    - introduction：纯文本作业内容介绍
    - file_content：Markdown 格式作业文件
    """
    from agent.tools import search_knowledge_base, get_current_time, calculate, web_search
    from agent.graphs.homework_graph import build_homework_graph
    from api.homework_api import router as homework_router

    config = AgentConfig(
        name="homework",
        description="作业生成助手 - 单智能体结构化输出，同时生成内容介绍和 Markdown 文件",
        router=homework_router,
        router_prefix="/api/homework",
        build_graph_func=build_homework_graph,
        tools=[search_knowledge_base, get_current_time, calculate, web_search],
        system_prompt=(
            "你是江苏大学AI通识课的作业生成助手。\n"
            "你需要同时完成两项任务：\n\n"
            "1. **introduction（作业内容介绍）**：纯文本格式，包含：\n"
            "   - 作业主题和目的：简要说明考察目标和学习目的\n"
            "   - 知识点覆盖范围：列出核心知识点和概念\n"
            "   - 题型说明：说明包含的题型（选择题、简答题、应用题等）\n"
            "   - 难度说明：整体难度水平和预期完成时间\n"
            "   - 参考资料提示：如有教材页数范围，标注参考页码\n\n"
            "2. **file_content（Markdown 作业文件）**：结构化 Markdown 格式，包含：\n"
            "   - 选择题（3-5道）：覆盖核心概念，每题4个选项，标注正确答案\n"
            "   - 简答题（2-3道）：考察理解深度和分析能力\n"
            "   - 应用题（1-2道）：考察实际运用能力\n"
            "   - 参考答案与解析：每道题附带详细解析\n\n"
            "Markdown 输出格式：\n"
            "```\n"
            "# 课程名称 - 章节范围 作业\n\n"
            "> **课程**：xxx\n"
            "> **教材**：xxx\n"
            "> **章节范围**：xxx\n"
            "> **总分**：100 分\n"
            "> **建议用时**：45 分钟\n\n"
            "## 一、选择题（每题10分，共30分）\n\n"
            "（题目内容）\n\n"
            "## 二、简答题（每题20分，共40分）\n\n"
            "（题目内容）\n\n"
            "## 三、应用题（每题30分，共30分）\n\n"
            "（题目内容）\n\n"
            "## 参考答案与解析\n\n"
            "（答案和解析，如有教材页码请标注）\n"
            "```\n\n"
            "重要规则：\n"
            "- **如果用户消息中包含【从教材中检索到的相关内容】，则必须严格基于该内容生成作业，不得使用教材外的知识或你自身的训练数据**\n"
            "- introduction 是纯文本介绍，不是 Markdown 格式\n"
            "- file_content 是完整的 Markdown 作业文件\n"
            "- 如果用户指定了教材页数，题目必须紧扣该范围，并在解析中引用具体页码\n"
            "- 如果没有指定教材，不要提及'未检测到教材'\n"
            "- 题目难度适中，与课程进度匹配，不要重复"
        ),
    )
    register_agent(config)


# ==================== 提问分析智能体 ====================

def _init_question_analysis_agent():
    """
    初始化 QuestionAnalysisAgent

    从 Redis 读取学生最近20条对话，使用 LLM 分析提问倾向。
    替代原 student_insight 中的 tendency_subgraph。
    """
    from agent.graphs.question_analysis_graph import build_question_analysis_graph
    from api.question_analysis_api import router as qa_router

    config = AgentConfig(
        name="question_analysis",
        description="提问分析助手 - 分析学生最近20条对话的提问倾向",
        router=qa_router,
        router_prefix="/api/question-analysis",
        build_graph_func=build_question_analysis_graph,
        tools=[],
        system_prompt=(
            "你是江苏大学AI通识课的提问分析助手。\n"
            "基于学生的最近20条对话记录，分析其提问倾向，包括：\n"
            "1. 提问主题分布\n"
            "2. 提问类型（概念理解/应用实践/拓展探索）\n"
            "3. 学习投入度评估\n"
            "4. 学习风格判断\n"
            "5. 针对性改进建议\n"
            "输出 JSON 格式的分析结果。"
        ),
    )
    register_agent(config)


# ==================== 学生洞察智能体 ====================

def _init_student_insight_agent():
    """
    初始化 StudentInsightAgent

    整合提问分析智能体的数据 + 作业数据，生成综合学情报告。
    不再单独分析提问倾向，而是调用 question_analysis agent 获取分析结果。
    """
    from agent.graphs.student_insight_graph import build_student_insight_graph
    from api.student_insight_api import router as insight_router

    config = AgentConfig(
        name="student_insight",
        description="学生洞察助手 - 基于提问分析+作业数据生成学情报告",
        router=insight_router,
        router_prefix="/api/student-insight",
        build_graph_func=build_student_insight_graph,
        tools=[],
        system_prompt=(
            "你是江苏大学AI通识课的学生洞察助手。\n"
            "你可以：\n"
            "1. 生成个性化学习报告：基于提问分析结果、能力图谱、作业数据，生成 Markdown 格式的学情报告\n"
        ),
    )
    register_agent(config)


# ==================== 知识图谱智能体 ====================

def _init_knowledge_graph_agent():
    """初始化 KnowledgeGraphAgent（课程知识图谱抽取）"""
    from api.knowledge_graph_api import router as kg_router

    config = AgentConfig(
        name="knowledge_graph",
        description="知识图谱助手 - 从课件、学生提问与作业错误中抽取知识点与关系",
        router=kg_router,
        router_prefix="/api/knowledge-graph",
        build_graph_func=None,
        tools=[],
        system_prompt=(
            "你是课程知识图谱构建智能体。\n"
            "根据课程章节、课件、学生高频提问主题与作业错误点，抽取知识点并建立关系，\n"
            "输出严格合法的 JSON（nodes 与 edges），供教师备课与学生复习使用。"
        ),
    )
    register_agent(config)


# ==================== Agent 类型 → 初始化函数映射 ====================

_INIT_MAP = {
    "chat": _init_chat_agent,
    "homework": _init_homework_agent,
    "student_insight": _init_student_insight_agent,
    "question_analysis": _init_question_analysis_agent,
    "knowledge_graph": _init_knowledge_graph_agent,
}


def init_agent(agent_type: str):
    """按 Agent 类型初始化，只加载当前 Agent 的依赖"""
    if agent_type in _INIT_MAP:
        _INIT_MAP[agent_type]()
    else:
        raise ValueError(f"未知的 Agent 类型: {agent_type}，可用: {list(_INIT_MAP.keys())}")


def init_all_agents():
    """初始化所有 Agent"""
    for init_fn in _INIT_MAP.values():
        init_fn()