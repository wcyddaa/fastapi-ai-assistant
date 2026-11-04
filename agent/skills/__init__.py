"""
Skill 系统 - 将工具包装为可插拔的 Skill 模块

每个 Skill 包含一组相关工具，支持动态加载/卸载。
后续可以对接 MCP 协议，让 Skill 通过 MCP Server 远程提供服务。
"""

from abc import ABC, abstractmethod
from typing import List
from langchain_core.tools import BaseTool


class BaseSkill(ABC):
    """Skill 抽象基类"""

    @property
    @abstractmethod
    def name(self) -> str:
        """Skill 名称"""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Skill 描述"""
        ...

    @property
    @abstractmethod
    def tools(self) -> List[BaseTool]:
        """该 Skill 包含的工具列表"""
        ...

    async def load(self):
        """加载 Skill（如初始化连接）"""
        pass

    async def unload(self):
        """卸载 Skill（如关闭连接）"""
        pass


class SkillManager:
    """Skill 管理器 - 负责加载/卸载/获取所有 Skill"""

    def __init__(self):
        self._skills: dict[str, BaseSkill] = {}

    def register(self, skill: BaseSkill):
        """注册 Skill"""
        self._skills[skill.name] = skill

    def unregister(self, name: str):
        """卸载 Skill"""
        if name in self._skills:
            self._skills.pop(name)

    def get_all_tools(self) -> List[BaseTool]:
        """获取所有已注册 Skill 的工具"""
        tools = []
        for skill in self._skills.values():
            tools.extend(skill.tools)
        return tools

    def get_skills_info(self) -> list[dict]:
        """获取所有 Skill 的元信息（用于 MCP 协议发现）"""
        return [
            {
                "name": skill.name,
                "description": skill.description,
                "tool_count": len(skill.tools),
            }
            for skill in self._skills.values()
        ]

    def get_skill(self, name: str) -> BaseSkill | None:
        """获取指定 Skill"""
        return self._skills.get(name)


# 全局 Skill 管理器实例
skill_manager = SkillManager()


# ==================== 注册内置 Skills ====================

def _register_builtin_skills():
    """注册内置 Skills（延迟导入，避免循环依赖）"""
    from agent.skills.rag_skill import RAGSkill
    from agent.skills.homework_skill import HomeworkSkill

    skill_manager.register(RAGSkill())
    skill_manager.register(HomeworkSkill())


# 自动注册
_register_builtin_skills()