import pytest

from agent_foundation.core.state import create_initial_state
from agent_foundation.core.tool_executor import ToolExecutor
from agent_foundation.middleware.planning import PlanningMiddleware


@pytest.mark.asyncio
async def test_write_todos() -> None:

    state = create_initial_state([])

    middleware = PlanningMiddleware()

    middleware.initialize_state(state)

    executor = ToolExecutor(middleware.get_tools(state))

    result = await executor.execute(
        {
            "name": "write_todos",
            "args": {
                "todos": [
                    {
                        "content": "架构审查",
                        "status": "pending",
                    }
                ]
            },
            "id": "call_001",
            "type": "tool_call",
        }
    )

    assert result.status == "success"

    assert state["todos"] == [
        {
            "content": "架构审查",
            "status": "pending",
        }
    ]
