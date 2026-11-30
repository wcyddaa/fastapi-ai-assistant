"""LLM 构建（唯一入口）

P1 修复：
1. 超时/重试统一设置（旧代码没有任何超时，供应商卡住就跟着卡）；
2. `maxTokens` 真正传给模型（旧代码读了配置却丢弃）；
3. 连接复用：同一 (模型/地址/参数) 只建一次客户端；
4. 默认非流式（旧代码 `streaming=True` 却调用 `ainvoke`，等于白开）。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Optional

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from core.config import settings

TIMEOUT_SECONDS = 60.0
MAX_RETRIES = 2


def _resolve(llm_config: Optional[Dict[str, Any]]):
    c = llm_config or {}
    temperature = c.get("temperature")
    return (
        c.get("modelName") or settings.OPENAI_MODEL_NAME,
        c.get("baseUrl") or settings.OPENAI_BASE_URL,
        c.get("apiKey") or settings.OPENAI_API_KEY,
        float(temperature if temperature is not None else settings.OPENAI_TEMPERATURE),
        int(c.get("maxTokens") or 4096),
        bool(c.get("streaming", False)),
    )


@lru_cache(maxsize=64)
def _base(model: str, base_url: str, api_key: str, temperature: float, max_tokens: int, streaming: bool) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=streaming,
        timeout=TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )


def get_llm(
    llm_config: Optional[Dict[str, Any]] = None,
    *,
    tools: Optional[list] = None,
    structured_schema: Any = None,
) -> BaseChatModel:
    """按配置取模型；需要时绑定工具或结构化输出"""
    llm = _base(*_resolve(llm_config))
    if structured_schema is not None:
        return llm.with_structured_output(structured_schema)
    if tools:
        return llm.bind_tools(tools)
    return llm
