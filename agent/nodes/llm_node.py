"""LLM 调用节点（P1 修复版）

- 统一走 `agent.llm.get_llm`：有超时、有重试、`maxTokens` 真正生效
- 结构化输出失败不再"静默降级"：记日志 + 标记 `degraded`，让上层能提示用户
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from agent.llm import get_llm
from agent.state import AgentState

logger = logging.getLogger(__name__)


class GenerationResult(BaseModel):
    """作业结构化输出"""

    introduction: str = Field(description="作业内容介绍（纯文本）")
    file_content: str = Field(description="Markdown 格式的完整作业文件")


def _build_messages(state: dict, system_prompt: str) -> list:
    messages = [SystemMessage(content=system_prompt)]
    for msg in state.get("messages", []):
        if isinstance(msg, BaseMessage):
            messages.append(msg)
        elif isinstance(msg, dict):
            role, content = msg.get("role", "user"), msg.get("content", "")
            messages.append(
                HumanMessage(content=content) if role == "user"
                else AIMessage(content=content) if role == "assistant"
                else SystemMessage(content=content)
            )
    return messages


async def call_model(state: AgentState, config: RunnableConfig) -> dict:
    cfg: Dict[str, Any] = config.get("configurable", {})
    llm = get_llm(cfg.get("llm_config"), tools=cfg.get("tools") or [])
    response = await llm.ainvoke(_build_messages(state, cfg.get("system_prompt", "你是AI助手。")))
    return {"messages": [response]}


async def call_model_structured(state: AgentState, config: RunnableConfig) -> dict:
    cfg: Dict[str, Any] = config.get("configurable", {})
    system_prompt = cfg.get("system_prompt", "你是AI助手。")
    messages = _build_messages(state, system_prompt)

    try:
        llm = get_llm(cfg.get("llm_config"), structured_schema=GenerationResult)
        result: GenerationResult = await llm.ainvoke(messages)
        return {
            "introduction": result.introduction,
            "file_content": result.file_content,
            "file_type": "md",
            "filename": "作业.md",
            "messages": [AIMessage(content=result.introduction)],
        }
    except Exception as e:  # noqa: BLE001 - 降级必须可见
        logger.warning("结构化输出失败，降级为纯文本：%s", e)
        llm = get_llm(cfg.get("llm_config"))
        response = await llm.ainvoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        return {
            "introduction": content,
            "file_content": content,
            "file_type": "md",
            "filename": "作业.md",
            "messages": [response],
            "degraded": ["structured_output"],
        }
