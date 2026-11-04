"""
MCP 适配器 - 为后续对接 MCP 协议预留接口

MCP (Model Context Protocol) 标准化了 AI 模型与外部工具的交互。
当前为骨架代码，后续可对接 MCP Server 实现远程工具调用。
"""

from typing import List, Dict, Any, Optional


class MCPToolDef:
    """MCP 工具定义（JSON-RPC 格式）"""
    name: str
    description: str
    input_schema: Dict[str, Any]


class MCPAdapter:
    """
    MCP 适配器

    负责将本地 Skill/Tool 转换为 MCP 协议格式，
    或从远端 MCP Server 发现工具并注册到本地 SkillManager。
    """

    def __init__(self):
        self._remote_tools: Dict[str, MCPToolDef] = {}

    async def discover_remote_tools(self, server_url: str) -> List[MCPToolDef]:
        """
        从远端 MCP Server 发现可用工具
        MCP 协议: tools/list
        """
        # TODO: 实现 MCP 协议客户端
        # 1. 建立 JSON-RPC 连接
        # 2. 发送 tools/list 请求
        # 3. 解析返回的工具定义
        return []

    async def call_remote_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """
        调用远端 MCP 工具
        MCP 协议: tools/call
        """
        # TODO: 实现 MCP 协议调用
        # 1. 发送 tools/call 请求
        # 2. 等待执行结果
        # 3. 返回结果
        raise NotImplementedError("MCP 远程调用尚未实现")

    def convert_to_mcp_schema(self, local_tools: list) -> List[MCPToolDef]:
        """
        将本地工具转换为 MCP 协议格式
        供外部 MCP Client 发现和调用本 Agent 的工具
        """
        # TODO: 实现本地工具到 MCP 格式的转换
        return []