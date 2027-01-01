import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_foundation import SubagentConfig, create_agent


@pytest.mark.asyncio
async def test_subagent_execution() -> None:
    model = MagicMock()

    model.bind_tools.return_value = model

    model.ainvoke = AsyncMock(
        side_effect=[
            # 第一次：主 Agent 委派任务
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "subagent_type": "reviewer",
                            "description": "审查代码",
                        },
                        "id": "call_001",
                    }
                ],
            ),
            # 第二次：子 Agent 返回结果
            AIMessage(content="子 Agent 执行完成"),
            # 第三次：主 Agent 汇总结果
            AIMessage(content="代码审查完成"),
        ]
    )

    subagents: list[SubagentConfig] = [
        {
            "name": "reviewer",
            "description": "代码审查",
            "system_prompt": "你是一名代码审查专家",
            "tools": [],
        }
    ]

    agent = create_agent(
        model=model,
        subagents=subagents,
    )

    state = await agent.ainvoke([HumanMessage(content="请审查代码")])

    assert state["status"] == "completed"
    assert state["iteration"] == 2
    assert state["messages"][-1].content == "代码审查完成"

    result = state["messages"][-2]

    assert isinstance(result, ToolMessage)
    assert isinstance(result.content, str)

    data = json.loads(result.content)

    assert data["subagent"] == "reviewer"
    assert data["status"] == "completed"
    assert data["result"] == "子 Agent 执行完成"

    assert model.ainvoke.await_count == 3
