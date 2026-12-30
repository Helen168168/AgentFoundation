import pytest
from langchain_core.messages import HumanMessage

from agent_foundation.core.state import (
    AgentState,
    create_initial_state,
)
from agent_foundation.middleware.base_interface import AgentMiddleware
from agent_foundation.middleware.manager import MiddlewareManager
from agent_foundation.middleware.model_limit import (
    ModelLimitMiddleware,
)


@pytest.mark.asyncio
async def test_middleware_order() -> None:

    events: list[str] = []

    class FirstMiddleware(AgentMiddleware):
        async def before_agent(
            self,
            state: AgentState,
        ) -> None:

            events.append("first_before")

        async def after_agent(
            self,
            state: AgentState,
        ) -> None:

            events.append("first_after")

    class SecondMiddleware(AgentMiddleware):
        async def before_agent(
            self,
            state: AgentState,
        ) -> None:

            events.append("second_before")

        async def after_agent(
            self,
            state: AgentState,
        ) -> None:

            events.append("second_after")

    manager = MiddlewareManager(
        [
            FirstMiddleware(),
            SecondMiddleware(),
        ]
    )

    state = create_initial_state([HumanMessage(content="测试")])

    await manager.before_agent(state)
    await manager.after_agent(state)

    assert events == [
        "first_before",
        "second_before",
        "second_after",
        "first_after",
    ]


@pytest.mark.asyncio
async def test_model_limit() -> None:

    middleware = ModelLimitMiddleware(max_calls=1)

    state = create_initial_state([])

    state["iteration"] = 1

    with pytest.raises(RuntimeError):
        await middleware.before_model(state)
