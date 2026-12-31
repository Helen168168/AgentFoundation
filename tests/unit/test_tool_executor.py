from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import tool

from agent_foundation import (
    create_agent,
    create_initial_state,
)
from agent_foundation.core.tool_executor import ToolExecutor


@pytest.mark.asyncio
async def test_tool_preserves_artifact_separately_from_content() -> None:
    @tool(response_format="content_and_artifact")
    def lookup(city: str) -> tuple[str, dict[str, int]]:
        """Return a forecast and its measurements."""
        return f"{city} is sunny", {"temperature": 25}

    result = await ToolExecutor([lookup]).execute(
        {"name": "lookup", "args": {"city": "Beijing"}, "id": "call_001", "type": "tool_call"}
    )

    assert result.status == "success"
    assert result.tool_call_id == "call_001"
    assert result.content == "Beijing is sunny"
    assert result.artifact == {"temperature": 25}


def get_data() -> str:
    """获取测试数据。"""
    return "测试数据"


@pytest.mark.asyncio
async def test_agent_without_tools() -> None:

    model = MagicMock()

    model.ainvoke = AsyncMock(return_value=AIMessage(content="任务完成"))

    agent = create_agent(model=model)

    state = create_initial_state([HumanMessage(content="测试任务")])

    result = await agent.ainvoke(state)

    assert result["status"] == "completed"
    assert result["iteration"] == 1
    assert result["messages"][-1].content == "任务完成"


@pytest.mark.asyncio
async def test_agent_loop() -> None:

    model = MagicMock()
    bound_model = MagicMock()

    model.bind_tools.return_value = bound_model

    bound_model.ainvoke = AsyncMock(
        side_effect=[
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
            AIMessage(content="任务完成"),
        ]
    )

    agent = create_agent(
        model=model,
        tools=[get_data],
    )

    state = create_initial_state([HumanMessage(content="获取数据")])

    result = await agent.ainvoke(state)

    assert result["status"] == "completed"
    assert result["iteration"] == 2
    assert len(result["messages"]) == 4

    tool_message = result["messages"][2]

    assert isinstance(tool_message, ToolMessage)
    assert tool_message.content == "测试数据"
    assert tool_message.tool_call_id == "call_001"

    # 验证工具执行结果确实反馈给第二轮模型调用。
    second_call = bound_model.ainvoke.await_args_list[1]

    second_messages = second_call.args[0]

    assert isinstance(second_messages[-1], ToolMessage)

    # 验证原始输入状态未被修改。
    assert state["iteration"] == 0
    assert state["status"] == "pending"
    assert len(state["messages"]) == 1


@pytest.mark.asyncio
async def test_model_call_limit() -> None:

    model = MagicMock()
    bound_model = MagicMock()

    model.bind_tools.return_value = bound_model

    bound_model.ainvoke = AsyncMock(
        return_value=AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_data",
                    "args": {},
                    "id": "call_001",
                    "type": "tool_call",
                }
            ],
        )
    )

    agent = create_agent(
        model=model,
        tools=[get_data],
        max_model_calls=1,
    )

    state = create_initial_state([HumanMessage(content="测试调用限制")])

    result = await agent.ainvoke(state)

    assert result["status"] == "failed"
    assert result["iteration"] == 1
    assert result["error"] == "超过最大模型调用次数"


@pytest.mark.asyncio
async def test_model_exception() -> None:

    model = MagicMock()

    model.ainvoke = AsyncMock(side_effect=RuntimeError("模型调用失败"))

    agent = create_agent(model=model)

    state = create_initial_state([HumanMessage(content="测试模型异常")])

    result = await agent.ainvoke(state)

    assert result["status"] == "failed"
    assert result["error"] == "模型调用失败"
