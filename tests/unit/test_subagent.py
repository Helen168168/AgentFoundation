import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage

from agent_foundation import create_agent
from agent_foundation.core.state import create_initial_state
from agent_foundation.core.tool_executor import ToolExecutor
from agent_foundation.middleware.subagent import (
    SubagentMiddleware,
    SubagentSpec,
)


@pytest.mark.asyncio
async def test_subagent_execution() -> None:

    model = MagicMock()

    model.ainvoke = AsyncMock(return_value=AIMessage(content="子 Agent 执行完成"))

    child = create_agent(model=model)

    middleware = SubagentMiddleware(
        {
            "reviewer": SubagentSpec(
                description="代码审查",
                agent=child,
            )
        }
    )

    state = create_initial_state([])

    executor = ToolExecutor(middleware.get_tools(state))

    result = await executor.execute(
        {
            "name": "task",
            "args": {
                "subagent_type": "reviewer",
                "description": "审查代码",
            },
            "id": "call_001",
            "type": "tool_call",
        }
    )

    assert isinstance(result.content, str)

    data = json.loads(result.content)

    assert data["status"] == "completed"

    assert data["result"] == "子 Agent 执行完成"

    assert state["messages"] == []
