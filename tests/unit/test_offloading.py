import json
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage

from agent_foundation.core.state import create_initial_state
from agent_foundation.core.tool_executor import ToolExecutor
from agent_foundation.infrastructure.context_store import (
    ContextStore,
)
from agent_foundation.middleware.offloading import (
    OffloadingMiddleware,
)


@pytest.mark.asyncio
async def test_offloading(
    tmp_path: Path,
) -> None:

    middleware = OffloadingMiddleware(
        max_tool_tokens=10,
        store=ContextStore(tmp_path),
    )

    state = create_initial_state([])

    middleware.initialize_state(state)

    original = "测试上下文内容" * 100

    result = await middleware.transform_tool_result(
        state,
        {
            "name": "get_data",
            "args": {},
            "id": "call_001",
            "type": "tool_call",
        },
        ToolMessage(
            content=original,
            tool_call_id="call_001",
        ),
    )

    assert isinstance(result.content, str)

    reference = json.loads(result.content)

    assert reference["offloaded"] is True

    assert result.tool_call_id == "call_001"

    executor = ToolExecutor(middleware.get_tools(state))

    page = await executor.execute(
        {
            "name": "read_context",
            "args": {
                "file_id": reference["file_id"],
            },
            "id": "call_002",
            "type": "tool_call",
        }
    )

    assert isinstance(page.content, str)

    data = json.loads(page.content)

    assert data["content"] == original

    # 验证其他任务不能读取当前任务的文件。
    other_state = create_initial_state([])

    middleware.initialize_state(other_state)

    other_executor = ToolExecutor(middleware.get_tools(other_state))

    denied = await other_executor.execute(
        {
            "name": "read_context",
            "args": {
                "file_id": reference["file_id"],
            },
            "id": "call_003",
            "type": "tool_call",
        }
    )

    assert denied.status == "error"
