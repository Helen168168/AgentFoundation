import pytest

from agent_foundation.core.state import create_initial_state
from agent_foundation.core.tool_executor import ToolExecutor
from agent_foundation.middleware.planning import PlanningMiddleware


@pytest.mark.asyncio
async def test_write_todos() -> None:

    state = create_initial_state([])

    middleware = PlanningMiddleware()

    executor = ToolExecutor(middleware.get_tools(state))

    assert state["extensions"] == {}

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

    planning_state = state["extensions"]["planning"]
    assert isinstance(planning_state, dict)
    assert planning_state["todos"] == [
        {
            "content": "架构审查",
            "status": "pending",
        }
    ]
    assert set(state["extensions"]) == {"planning"}
