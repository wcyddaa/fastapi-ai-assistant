"""测试脚本 - 验证 LangGraph 调用"""
import asyncio
import traceback
from agents.registry import init_agent
from agents import get_agent_config


async def main():
    try:
        init_agent("chat")
        config = get_agent_config("chat")
        print(f"✅ 工具: {[t.name for t in config.tools]}")

        graph = config.build_graph_func(config.tools, config.system_prompt)
        print("✅ 图构建成功")

        from langchain_core.messages import HumanMessage, SystemMessage

        run_config = {
            "configurable": {
                "thread_id": "test-session-001",
                "tools": config.tools,
                "system_prompt": config.system_prompt,
            }
        }

        result = await graph.ainvoke(
            {"messages": [SystemMessage(content="你是助手"), HumanMessage(content="你好")]},
            run_config,
        )
        print("✅ 调用成功")
        response = result["messages"][-1].content if result.get("messages") else ""
        print(f"响应: {response[:200]}")
    except Exception as e:
        traceback.print_exc()


asyncio.run(main())