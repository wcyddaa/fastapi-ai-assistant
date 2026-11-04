"""
LLM 调用节点

支持两种模式：
- 普通模式：chat agent 使用，返回 AIMessage
- 结构化模式：homework agent 使用，通过 with_structured_output 同时输出
  introduction（纯文本介绍）和 file_content（Markdown 文件内容）
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from core.config import settings
from agent.state import AgentState


# ==================== 结构化输出模型 ====================

class GenerationResult(BaseModel):
    """单智能体结构化输出 — 同时生成介绍和文件内容"""
    introduction: str = Field(
        description="作业内容介绍（纯文本），包括主题目的、知识点覆盖、题型说明、难度说明"
    )
    file_content: str = Field(
        description="Markdown 格式的完整作业文件内容，包含题目和参考答案"
    )


# ==================== LLM 工厂 ====================

def _create_llm(
    tools: List,
    llm_config: Optional[Dict[str, Any]] = None,
    structured: bool = False,
) -> ChatOpenAI:
    """创建 LLM 实例，可选绑定工具或结构化输出"""
    if llm_config:
        model_name = llm_config.get("modelName", settings.OPENAI_MODEL_NAME)
        api_key = llm_config.get("apiKey", settings.OPENAI_API_KEY)
        base_url = llm_config.get("baseUrl", settings.OPENAI_BASE_URL)
        temperature = llm_config.get("temperature", settings.OPENAI_TEMPERATURE)
    else:
        model_name = settings.OPENAI_MODEL_NAME
        api_key = settings.OPENAI_API_KEY
        base_url = settings.OPENAI_BASE_URL
        temperature = settings.OPENAI_TEMPERATURE

    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        streaming=True,
    )

    if structured:
        return llm.with_structured_output(GenerationResult)
    if tools:
        return llm.bind_tools(tools)
    return llm


# ==================== 消息构建 ====================

def _build_messages(state: dict, system_prompt: str) -> list:
    """构建消息列表：system + history + current"""
    messages = [SystemMessage(content=system_prompt)]
    for msg in state.get("messages", []):
        if isinstance(msg, BaseMessage):
            messages.append(msg)
        elif isinstance(msg, dict):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
            elif role == "system":
                messages.append(SystemMessage(content=content))
    return messages


# ==================== 节点函数 ====================

async def call_model(state: AgentState, config: RunnableConfig) -> dict:
    """
    普通 LLM 调用节点（chat agent 使用）

    从 config 中获取 tools、system_prompt 和 llm_config，调用 LLM 并返回结果。
    """
    run_config = config.get("configurable", {})
    tools = run_config.get("tools", [])
    system_prompt = run_config.get("system_prompt", "你是AI助手。")
    llm_config = run_config.get("llm_config", None)

    llm = _create_llm(tools, llm_config)
    messages = _build_messages(state, system_prompt)
    response = await llm.ainvoke(messages)
    return {"messages": [response]}


async def call_model_structured(state: AgentState, config: RunnableConfig) -> dict:
    """
    结构化 LLM 调用节点（homework agent 使用）

    使用 with_structured_output 让模型同时输出：
    - introduction：纯文本作业内容介绍
    - file_content：Markdown 格式作业文件

    结果写入 state 的 introduction 和 file_content 字段。
    """
    run_config = config.get("configurable", {})
    system_prompt = run_config.get("system_prompt", "你是AI助手。")
    llm_config = run_config.get("llm_config", None)

    llm = _create_llm([], llm_config, structured=True)
    messages = _build_messages(state, system_prompt)

    try:
        result: GenerationResult = await llm.ainvoke(messages)
        return {
            "introduction": result.introduction,
            "file_content": result.file_content,
            "file_type": "md",
            "filename": "作业.md",
            "messages": [AIMessage(content=result.introduction)],
        }
    except Exception:
        # 结构化输出失败时回退到普通模式
        llm_fallback = _create_llm([], llm_config)
        response = await llm_fallback.ainvoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        return {
            "introduction": content,
            "file_content": content,
            "file_type": "md",
            "filename": "作业.md",
            "messages": [response],
        }