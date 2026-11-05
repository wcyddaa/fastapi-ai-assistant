"""
共享服务层 - 基于 Redis 的会话管理和 Agent 调用

提供两个接口：
- get_response：支持教学班模式的对话（chat agent），返回回答文本、提示与引用来源
- get_structured_response：结构化输出（homework agent），返回 state 中的 introduction + file_content
"""

import asyncio
import logging
from typing import List, Optional, Dict, Any
from langchain_core.messages import HumanMessage, AIMessage

from core import redis as redis_store
from core.config_client import get_llm_config, get_class_agent_config, report_agent_usage
from models.schemas import Message
from agents import get_agent_config
from agent.tools import (
    make_class_rag_tools,
    retrieve_class_knowledge,
    get_current_time,
    calculate,
)
from core.learning_client import log_student_question
from core.conversation_store import save_user_conversation, update_conversation_answer
from service.class_context import get_class_profile
from service.prompt_builder import build_class_system_prompt, format_knowledge_block

logger = logging.getLogger(__name__)


def _extract_usage_tokens(result: Dict[str, Any]) -> int:
    """从 LangGraph 执行结果中提取 token 用量，缺失时按字符数粗略估算"""
    total = 0
    found = False
    for msg in result.get("messages") or []:
        usage = getattr(msg, "usage_metadata", None)
        if usage:
            found = True
            total += int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0)
            continue
        meta = getattr(msg, "response_metadata", None) or {}
        token_usage = meta.get("token_usage") or meta.get("usage") or {}
        if token_usage:
            found = True
            total += int(token_usage.get("total_tokens") or 0)
    if found and total > 0:
        return total

    messages = result.get("messages") or []
    if messages:
        last = messages[-1]
        content = getattr(last, "content", "") or ""
        return max(len(str(content)) // 4, 1)
    return 0


def _build_input_messages(history: List[Message], current_message: str, system_prompt: str) -> list:
    """构建 LangGraph 输入消息列表"""
    from langchain_core.messages import SystemMessage
    input_messages = [SystemMessage(content=system_prompt)]
    for msg in history:
        if msg.role == "user":
            input_messages.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            input_messages.append(AIMessage(content=msg.content))
    input_messages.append(HumanMessage(content=current_message))
    return input_messages


def _build_run_config(
    config: Any,
    system_prompt: str,
    session_id: str,
    agent_type: str,
    llm_config: Dict[str, Any],
    tools: list,
) -> dict:
    """构建 LangGraph 运行配置"""
    return {
        "configurable": {
            "thread_id": session_id,
            "tools": tools,
            "system_prompt": system_prompt,
            "session_id": session_id,
            "agent_type": agent_type,
            "llm_config": llm_config,
        }
    }


async def _persist_messages(session_id: str, user_message: str, assistant_response: str):
    """将对话消息持久化到 Redis"""
    user_msg = Message(role="user", content=user_message)
    await redis_store.append_message(session_id, user_msg)
    assistant_msg = Message(role="assistant", content=assistant_response)
    await redis_store.append_message(session_id, assistant_msg)


async def get_response(
    agent_type: str,
    message: str,
    session_id: str,
    system_prompt: str,
    class_id: Optional[int] = None,
    student_id: Optional[int] = None,
    student_name: Optional[str] = None,
    agent_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    普通对话响应（chat agent 使用）

    支持两种模式：
    - 无 class_id：普通对话，使用默认工具和系统提示词
    - 有 class_id：教学班模式
        1. 读取教师的智能体实例配置（模型、密钥、限额、自定义提示词）
        2. 聚合教学班上下文（班级、人数、学生、教材、课程）
        3. RAG 先行检索本班教材，把命中片段直接注入本轮输入
        4. 按「基础规则 + 教师角色 + 班级事实」分层组装系统提示词
      这样即使模型没有主动调用检索工具，也一定有教材依据可用，避免凭空编造。

    Returns:
        {"response": str, "warning": Optional[str], "sources": List[dict]}
    """
    config = get_agent_config(agent_type)

    tools = config.tools
    final_system_prompt = system_prompt
    llm_config = await get_llm_config(agent_type)
    runtime_config_id: Optional[int] = None
    warning: Optional[str] = None
    sources: List[Dict[str, Any]] = []
    llm_message = message

    if class_id is not None:
        # 教学班模式：必须使用该教学班已启用的问答智能体，不再回退到通用对话
        logger.info(f"收到教学班对话请求: class_id={class_id}, agent={agent_name}, student_id={student_id}")
        class_config = await get_class_agent_config(class_id, agent_name)
        if not class_config:
            raise ValueError("该教学班未配置可用的问答智能体，请联系教师配置后再提问")
        agent_type_cfg = str(class_config.get("agentType") or "chat")
        if agent_type_cfg != "chat":
            raise ValueError("该实例不是问答智能体，请选择教学班的问答智能体")
        runtime_config_id = class_config.get("id")

        # 使用教师填写的模型与 API 密钥（不再依赖环境变量）
        if class_config.get("apiKey"):
            llm_config = {
                "modelName": class_config.get("modelName") or llm_config.get("modelName"),
                "baseUrl": class_config.get("baseUrl") or llm_config.get("baseUrl"),
                "apiKey": class_config["apiKey"],
                "temperature": class_config.get("temperature")
                if class_config.get("temperature") is not None else llm_config.get("temperature"),
                "maxTokens": class_config.get("maxTokens") or llm_config.get("maxTokens", 4096),
            }
            logger.info(f"教学班 {class_id}: 使用教师配置的模型 {llm_config['modelName']}")
        else:
            # 兼容旧配置：通过关联模型配置读取
            model_config = class_config.get("modelConfig")
            if model_config:
                llm_config = {
                    "modelName": model_config.get("modelName", llm_config.get("modelName")),
                    "baseUrl": model_config.get("baseUrl", llm_config.get("baseUrl")),
                    "apiKey": model_config.get("apiKey", llm_config.get("apiKey")),
                    "temperature": model_config.get("temperature", llm_config.get("temperature")),
                    "maxTokens": model_config.get("maxTokens", llm_config.get("maxTokens", 4096)),
                }
            else:
                logger.warning(f"教学班 {class_id}: 教师未填写 APIKey，回退到默认模型配置")

        # 1) 聚合教学班上下文（同步 IO 放到线程池，避免阻塞事件循环）
        profile = await asyncio.to_thread(get_class_profile, class_id)

        # 2) RAG 先行：先检索再提问，保证模型拿到教材依据
        knowledge = await retrieve_class_knowledge(class_id, message, top_k=6)
        sources = [
            {
                "textbookId": r.get("textbookId"),
                "textbookTitle": r.get("textbookTitle"),
                "startPage": r.get("startPage"),
                "endPage": r.get("endPage"),
                "score": round(float(r.get("score") or 0), 4),
            }
            for r in knowledge
        ]

        if not knowledge:
            if profile.get("textbooks"):
                warning = "本班教材中未检索到与问题直接相关的内容，回答中已标注通用知识部分"
            else:
                warning = "当前教学班未绑定教材，本次回答基于通用知识"
            logger.warning(
                f"教学班 {class_id}: 教材检索无命中, 教材数={len(profile.get('textbooks') or [])}"
            )
        else:
            page_ranges = [
                "{}-{}".format(r.get("startPage"), r.get("endPage")) for r in knowledge[:3]
            ]
            logger.info(
                f"教学班 {class_id}: 教材检索命中 {len(knowledge)} 段, 页码范围={page_ranges}"
            )

        # 3) 分层提示词：基础规则始终生效，教师提示词作为追加人设
        final_system_prompt = build_class_system_prompt(
            base_prompt=system_prompt,
            profile=profile,
            teacher_prompt=class_config.get("systemPrompt") or "",
            role_definition=class_config.get("roleDefinition") or "",
            has_tools=True,
            student_name=student_name,
        )

        # 4) 检索结果只注入本轮输入，不写入历史，避免污染后续会话
        llm_message = f"{format_knowledge_block(message, knowledge)}\n\n【学生提问】\n{message}"

        # 使用班级隔离的 RAG 工具：class_id 在服务端固定，模型无法切换到其它教学班
        tools = [get_current_time, calculate, *make_class_rag_tools(class_id)]

    graph = config.build_graph_func(tools, final_system_prompt)
    history = await redis_store.get_messages(session_id)

    input_messages = _build_input_messages(history, llm_message, final_system_prompt)
    run_config = _build_run_config(
        config, final_system_prompt, session_id, agent_type, llm_config, tools
    )

    result = await graph.ainvoke({"messages": input_messages}, run_config)

    response = result["messages"][-1].content if result.get("messages") else ""
    # 历史里保存学生原始问题，不保存注入的检索块
    await _persist_messages(session_id, message, response)

    # 回写教学班智能体 token / 调用次数用量
    if runtime_config_id:
        await report_agent_usage(runtime_config_id, _extract_usage_tokens(result))

    # 如果有教学班，记录提问到 xs-learning + Redis 用户对话存储
    if class_id is not None and student_id is not None:
        await log_student_question(
            class_id=class_id,
            student_id=student_id,
            student_name=student_name or "",
            question=message,
            answer=response,
        )
        # 同时保存到 Redis 用户对话存储（最近20条）
        await save_user_conversation(
            user_id=student_id,
            role="user",
            content=message,
            class_id=class_id,
            student_name=student_name or "",
        )
        await update_conversation_answer(
            user_id=student_id,
            question=message,
            answer=response,
            class_id=class_id,
            student_name=student_name or "",
        )

    return {"response": response, "warning": warning, "sources": sources}


async def get_structured_response(
    agent_type: str,
    message: str,
    session_id: str,
    system_prompt: str,
) -> Dict[str, str]:
    """
    结构化响应（homework agent 使用）

    从 state 中提取 introduction 和 file_content。
    单智能体在一次调用中同时生成两者。
    """
    config = get_agent_config(agent_type)
    graph = config.build_graph_func(config.tools, system_prompt)

    llm_config = await get_llm_config(agent_type)
    history = await redis_store.get_messages(session_id)

    input_messages = _build_input_messages(history, message, system_prompt)
    run_config = _build_run_config(config, system_prompt, session_id, agent_type, llm_config, config.tools)

    result = await graph.ainvoke({"messages": input_messages}, run_config)

    introduction = result.get("introduction", "")
    file_content = result.get("file_content", "")

    if not introduction and result.get("messages"):
        introduction = result["messages"][-1].content

    await _persist_messages(session_id, message, introduction)

    return {
        "introduction": introduction,
        "file_content": file_content,
        "file_type": result.get("file_type", "md"),
        "filename": result.get("filename", "作业.md"),
    }