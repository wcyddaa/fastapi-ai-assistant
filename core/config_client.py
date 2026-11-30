"""
配置服务客户端 - 调用 xs-config 服务获取模型配置

提供统一的模型配置获取接口，支持大语言模型(LLM)和文本转向量(EMBEDDING)两种类型。
"""
import asyncio
import logging
import time
from typing import Optional, Dict, Any

import httpx

from core.config import settings
from core.discovery import service_url

logger = logging.getLogger(__name__)

# xs-config 配置服务地址


# 内部服务令牌（xs-config 内部接口鉴权）
INTERNAL_HEADERS = {"X-Internal-Token": settings.XS_INTERNAL_TOKEN}

# 向量模型配置缓存：避免每次请求都访问 xs-config，同时不在进程外暴露密钥
_EMBEDDING_CACHE_TTL = 300  # 秒
_embedding_cache: Optional[Dict[str, Any]] = None
_embedding_cached_at = 0.0
_embedding_lock = asyncio.Lock()


def mask_secret(value: Optional[str]) -> str:
    """日志中使用的密钥掩码，任何情况下都不输出完整密钥"""
    if not value:
        return "<empty>"
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}***{value[-2:]}"


async def get_model_config(
    config_type: str,
    agent_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    从 xs-config 服务获取模型配置

    Args:
        config_type: 配置类型 (LLM / EMBEDDING)
        agent_name: 智能体名称 (如 chat, homework)，可选

    Returns:
        包含 modelName, baseUrl, apiKey, temperature, maxTokens 的字典
    """
    url = f"{service_url('xs-config')}/api/model-config/agent-config"
    params = {"configType": config_type}
    if agent_name:
        params["agentName"] = agent_name

    try:
        # trust_env=False：避免本机 HTTP_PROXY/HTTPS_PROXY 把 localhost 请求转发出去
        async with httpx.AsyncClient(timeout=10.0, headers=INTERNAL_HEADERS, trust_env=False) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            body = resp.json()

        if body.get("code") != 200:
            logger.warning(f"获取模型配置失败: {body.get('message')}")
            return None

        return body.get("data")
    except httpx.RequestError as e:
        logger.warning(f"配置服务连接失败: {e}")
        return None
    except Exception as e:
        logger.warning(f"获取模型配置异常: {e}")
        return None


async def get_llm_config(agent_name: str) -> Optional[Dict[str, Any]]:
    """获取大语言模型配置"""
    config = await get_model_config("LLM", agent_name)
    if config is None:
        # 回退到 settings 默认配置
        return {
            "modelName": settings.OPENAI_MODEL_NAME,
            "baseUrl": settings.OPENAI_BASE_URL,
            "apiKey": settings.OPENAI_API_KEY,
            "temperature": settings.OPENAI_TEMPERATURE,
            "maxTokens": 4096,
        }
    return config


async def get_embedding_config(force_refresh: bool = False) -> Optional[Dict[str, Any]]:
    """
    获取文本转向量模型配置（唯一来源：xs-config 的受保护内部接口）。

    密钥不会从环境变量读取，也不会写入日志；结果在进程内缓存 5 分钟。
    未配置时返回 None，调用方应提示管理员在「模型配置」中填写 EMBEDDING 模型。
    """
    global _embedding_cache, _embedding_cached_at

    now = time.monotonic()
    if not force_refresh and _embedding_cache and now - _embedding_cached_at < _EMBEDDING_CACHE_TTL:
        return _embedding_cache

    async with _embedding_lock:
        now = time.monotonic()
        if not force_refresh and _embedding_cache and now - _embedding_cached_at < _EMBEDDING_CACHE_TTL:
            return _embedding_cache

        config = await get_model_config("EMBEDDING", "default")
        if not config:
            logger.warning("xs-config 未返回 EMBEDDING 配置，请管理员在「模型配置」中填写并发布")
            return None

        api_key = config.get("apiKey")
        if not api_key or not str(api_key).strip():
            logger.warning(
                "xs-config 中的 EMBEDDING 配置缺少 apiKey（model=%s, baseUrl=%s）",
                config.get("modelName"), config.get("baseUrl"),
            )
            return None

        result = {
            "modelName": config.get("modelName") or "BAAI/bge-m3",
            "baseUrl": config.get("baseUrl") or "https://api.siliconflow.cn",
            "apiKey": api_key,
            "temperature": config.get("temperature") or 0.0,
            "maxTokens": config.get("maxTokens") or 0,
        }
        _embedding_cache = result
        _embedding_cached_at = now
        logger.info(
            "已从 xs-config 加载 EMBEDDING 配置: model=%s, baseUrl=%s, apiKey=%s",
            result["modelName"], result["baseUrl"], mask_secret(api_key),
        )
        return result


async def get_agent_names(config_type: str = "LLM") -> list[str]:
    """获取可用的智能体名称列表"""
    url = f"{service_url('xs-config')}/api/model-config/agent-names"
    params = {"configType": config_type}

    try:
        # trust_env=False：避免本机 HTTP_PROXY/HTTPS_PROXY 把 localhost 请求转发出去
        async with httpx.AsyncClient(timeout=10.0, headers=INTERNAL_HEADERS, trust_env=False) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            body = resp.json()

        if body.get("code") != 200:
            return []

        return body.get("data", [])
    except Exception:
        return []


async def detect_and_clean_agents(config_type: str = "LLM") -> list[str]:
    """
    检测可用智能体，清理不可用的智能体配置

    从数据库中获取已配置的智能体列表，与当前 FastAPI 注册的 Agent 比对，
    不匹配的从数据库（Redis）中删除。
    """
    from agents import AGENT_META

    db_agents = await get_agent_names(config_type)
    registered_agents = list(AGENT_META.keys())

    # 找出数据库中但不在注册表中的智能体
    invalid_agents = [a for a in db_agents if a not in registered_agents]

    if invalid_agents:
        for agent_name in invalid_agents:
            try:
                # trust_env=False：避免本机 HTTP_PROXY/HTTPS_PROXY 把 localhost 请求转发出去
                async with httpx.AsyncClient(timeout=10.0, headers=INTERNAL_HEADERS, trust_env=False) as client:
                    # 删除数据库中不可用的智能体配置
                    list_url = f"{service_url('xs-config')}/api/model-config/by-agent"
                    resp = await client.get(list_url, params={
                        "configType": config_type,
                        "agentName": agent_name,
                    })
                    body = resp.json()
                    if body.get("code") == 200:
                        configs = body.get("data", [])
                        for config in configs:
                            del_url = f"{service_url('xs-config')}/api/model-config/{config['id']}"
                            await client.delete(del_url)
            except Exception as e:
                logger.warning(f"清理无效智能体 {agent_name} 失败: {e}")

    return [a for a in db_agents if a in registered_agents]


class QuotaExceededError(Exception):
    """教学班智能体用量超出教师设定的限额"""


async def get_class_agent_config(
    class_id: int, agent_name: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    从 xs-config 获取教学班智能体运行时配置（含教师填写的 API 密钥与限额）

    Args:
        class_id: 教学班ID
        agent_name: 智能体名称，为空时取教学班第一个启用的智能体

    Returns:
        包含 systemPrompt, apiKey, baseUrl, modelName, temperature, maxTokens,
        tokenLimit, tokenUsed 等的字典；未配置返回 None。
        超出教师设定的 token/次数限额时抛出 QuotaExceededError。
    """
    url = f"{service_url('xs-config')}/api/agent-class-config/runtime/{class_id}"
    params = {"agentName": agent_name} if agent_name else None

    try:
        # trust_env=False：避免本机 HTTP_PROXY/HTTPS_PROXY 把 localhost 请求转发出去
        async with httpx.AsyncClient(timeout=10.0, headers=INTERNAL_HEADERS, trust_env=False) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            body = resp.json()

        code = body.get("code")
        if code == 429:
            message = body.get("message") or "该智能体用量已达教师设定的上限"
            logger.warning(f"教学班 {class_id} 智能体限额拦截: {message}")
            raise QuotaExceededError(message)
        if code != 200:
            logger.warning(
                f"教学班 {class_id} 智能体配置获取失败: "
                f"code={code}, message={body.get('message')}"
            )
            return None

        config = body.get("data")
        if not config:
            logger.info(f"教学班 {class_id} 无智能体配置数据")
            return None

        logger.info(
            f"教学班 {class_id} 智能体配置加载成功: agent={config.get('agentName')}, "
            f"model={config.get('modelName')}, tokenUsed={config.get('tokenUsed')}/"
            f"{config.get('tokenLimit')}"
        )

        # 兼容旧字段：若存在关联模型配置则补齐模型详情
        model_config_id = config.get("modelConfigId")
        if model_config_id and not config.get("apiKey"):
            model_config = await get_model_config_by_id(model_config_id)
            if model_config:
                config["modelConfig"] = model_config

        return config
    except QuotaExceededError:
        raise
    except httpx.HTTPError as e:
        logger.warning(f"教学班 {class_id} 配置服务HTTP请求失败: {e}")
        return None
    except Exception as e:
        logger.warning(f"教学班 {class_id} 配置获取异常: {type(e).__name__}: {e}")
        return None


async def report_agent_usage(config_id: int, tokens: int) -> None:
    """向 xs-config 回写教学班智能体的 token / 调用次数用量"""
    if not config_id:
        return
    url = f"{service_url('xs-config')}/api/agent-class-config/{config_id}/usage"
    try:
        async with httpx.AsyncClient(timeout=5.0, headers=INTERNAL_HEADERS, trust_env=False) as client:
            await client.post(url, json={"tokens": max(int(tokens), 0)})
    except Exception as e:
        logger.warning(f"上报智能体用量失败(id={config_id}): {e}")


async def get_model_config_by_id(model_config_id: int) -> Optional[Dict[str, Any]]:
    """根据模型配置ID获取详情"""
    url = f"{service_url('xs-config')}/api/model-config/{model_config_id}"
    try:
        # trust_env=False：避免本机 HTTP_PROXY/HTTPS_PROXY 把 localhost 请求转发出去
        async with httpx.AsyncClient(timeout=10.0, headers=INTERNAL_HEADERS, trust_env=False) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            body = resp.json()
        if body.get("code") == 200:
            return body.get("data")
        return None
    except Exception:
        return None