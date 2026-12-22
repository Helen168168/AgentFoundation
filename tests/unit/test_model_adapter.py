from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool

from agent_foundation.models.model_adapter import ModelAdapter


@pytest.mark.asyncio
async def test_model_invoke() -> None:

    model = MagicMock()

    model.ainvoke = AsyncMock(return_value=AIMessage(content="测试成功"))

    adapter = ModelAdapter(model)

    result = await adapter.ainvoke(messages=[HumanMessage(content="测试")])

    assert result.content == "测试成功"

    model.ainvoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_model_bind_tools() -> None:

    def get_data() -> str:
        """获取测试数据。"""
        return "data"

    tool = StructuredTool.from_function(get_data)

    model = MagicMock()
    bound_model = MagicMock()

    bound_model.ainvoke = AsyncMock(return_value=AIMessage(content="成功"))

    model.bind_tools.return_value = bound_model

    adapter = ModelAdapter(model)

    result = await adapter.ainvoke(
        messages=[HumanMessage(content="测试")],
        tools=[tool],
    )

    model.bind_tools.assert_called_once_with([tool])

    bound_model.ainvoke.assert_awaited_once()

    assert result.content == "成功"


@pytest.mark.asyncio
async def test_invalid_model_response() -> None:

    model = MagicMock()

    model.ainvoke = AsyncMock(return_value=HumanMessage(content="无效响应"))

    adapter = ModelAdapter(model)

    with pytest.raises(TypeError):
        await adapter.ainvoke(messages=[HumanMessage(content="测试")])
