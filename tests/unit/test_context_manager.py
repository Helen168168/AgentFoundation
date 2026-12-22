from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)

from agent_foundation.infrastructure.context_manager import (
    ContextManager,
)


@pytest.mark.asyncio
async def test_context_without_compression() -> None:

    model = MagicMock()

    manager = ContextManager(
        model=model,
        max_tokens=16000,
    )

    messages: list[BaseMessage] = [HumanMessage(content="测试任务")]

    result = await manager.compress(messages)

    assert result == messages


@pytest.mark.asyncio
async def test_context_compression() -> None:

    model = MagicMock()

    model.ainvoke = AsyncMock(return_value=AIMessage(content="历史任务已完成"))

    manager = ContextManager(
        model=model,
        max_tokens=1000,
    )

    messages: list[BaseMessage] = [
        HumanMessage(content="原始任务"),
        AIMessage(content="历史内容" * 3000),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_data",
                    "args": {},
                    "id": "call_001",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content="最新工具结果",
            tool_call_id="call_001",
        ),
    ]

    result = await manager.compress(messages)

    assert result[0].content == "原始任务"

    assert "历史执行摘要" in str(result[1].content)

    assert isinstance(
        result[-1],
        ToolMessage,
    )

    assert result[-1].tool_call_id == "call_001"

    model.ainvoke.assert_awaited_once()
