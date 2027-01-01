import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from agent_foundation.core.exceptions import ContextBudgetError
from agent_foundation.core.state import AgentState, create_initial_state
from agent_foundation.factory import create_agent
from agent_foundation.middleware.base_interface import AgentMiddleware
from agent_foundation.middleware.storage import StorageMiddleware
from agent_foundation.models.token_counter import TokenCounter


@pytest.mark.parametrize(
    ("model_delta", "manual_delta", "allowed"),
    [(0, None, True), (-1, None, False), (-1, 1, False), (1, -1, False), (None, 0, True)],
)
async def test_profile_input_limit(
    model_delta: int | None, manual_delta: int | None, allowed: bool
) -> None:
    messages = [HumanMessage(content="你好")]
    size = TokenCounter(Characters()).estimate_input(messages)
    model = MagicMock()
    model.profile = {"max_output_tokens": 1000}
    if model_delta is not None:
        model.profile["max_input_tokens"] = size + model_delta
    model.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
    agent = create_agent(
        model,
        tokenizer=Characters(),
        max_context_tokens=size + 10,
        max_output_tokens=5,
        max_input_tokens=None if manual_delta is None else size + manual_delta,
    )
    if allowed:
        assert (await agent.ainvoke(messages))["status"] == "completed"
        model.ainvoke.assert_awaited_once_with(messages)
    else:
        with pytest.raises(
            ContextBudgetError, match=f"Input {size} tokens exceeds budget {size - 1}"
        ):
            await agent.ainvoke(messages)
        model.ainvoke.assert_not_called()


class Characters:
    def encode(self, text: str) -> range:
        return range(len(text))


def history(task: str = "task") -> list[BaseMessage]:
    return [
        SystemMessage(content="rules"),
        HumanMessage(content=task),
        AIMessage(content=task * 2000),
        HumanMessage(content="old"),
        AIMessage(content="old answer"),
        HumanMessage(content="recent"),
        AIMessage(content="recent answer"),
        HumanMessage(content="now"),
    ]


@pytest.mark.asyncio
async def test_final_budget_and_hooks() -> None:
    model = MagicMock()
    model.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
    hook = MagicMock(spec=AgentMiddleware)
    hook.get_tools.return_value = []
    hook.get_system_prompt.return_value = "custom"
    original = history()
    expected = [SystemMessage(content="base\n\ncustom"), *original]
    size = TokenCounter(Characters()).estimate_input(expected)
    agent = create_agent(
        model,
        tokenizer=Characters(),
        system_prompt="base",
        max_context_tokens=size + 100,
        max_output_tokens=100,
        middlewares=[hook],
    )
    state = await agent.ainvoke(create_initial_state(original))
    hook.before_model.assert_awaited_once()
    model.ainvoke.assert_awaited_once()
    sent = model.ainvoke.await_args.args[0]
    assert sent == expected
    assert state["messages"] == [*original, AIMessage(content="ok")]
    assert state["iteration"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("use_tool", [False, True])
async def test_fixed_cost_blocks_adapter(use_tool: bool) -> None:
    def lookup(city: str) -> str:
        """Query a city's weather."""
        return city

    model = MagicMock()
    agent = create_agent(
        model,
        tools=[lookup] if use_tool else [],
        system_prompt="" if use_tool else "x" * 100,
        tokenizer=Characters(),
        max_context_tokens=150,
        max_output_tokens=50,
    )
    with pytest.raises(ContextBudgetError):
        await agent.ainvoke(create_initial_state([HumanMessage(content="hi")]))
    model.bind_tools.assert_not_called()
    model.ainvoke.assert_not_called()


@pytest.mark.parametrize("use_input_limit", [True, False])
def test_one_token_over_budget_blocks_model(use_input_limit: bool) -> None:
    model = MagicMock()
    size = TokenCounter(Characters()).estimate_input(history())
    agent = create_agent(
        model,
        max_context_tokens=size if use_input_limit else size - 1,
        max_input_tokens=size - 1 if use_input_limit else None,
        tokenizer=Characters(),
    )
    with pytest.raises(ContextBudgetError, match=f"Input {size} tokens exceeds budget {size - 1}"):
        agent.invoke(history())
    model.ainvoke.assert_not_called()


@pytest.mark.asyncio
async def test_recheck_after_tool() -> None:
    def lookup() -> str:
        """Return a large result."""
        return "x" * 4000

    model = MagicMock()
    model.bind_tools.return_value = model
    model.ainvoke = AsyncMock(
        return_value=AIMessage(content="", tool_calls=[{"id": "a", "name": "lookup", "args": {}}])
    )
    agent = create_agent(model, tools=[lookup], tokenizer=Characters(), max_context_tokens=1000)
    with pytest.raises(ContextBudgetError):
        await agent.ainvoke([HumanMessage(content="task")])
    model.ainvoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_parallel_storage_and_usage(tmp_path: Path) -> None:
    model = MagicMock()
    model.bind_tools.return_value = model
    barrier = asyncio.Barrier(2)

    async def respond(messages: list[BaseMessage]) -> AIMessage:
        await barrier.wait()
        task = str(messages[2].content)
        assert messages[1:] == history(task)
        assert not list(tmp_path.iterdir())
        return AIMessage(
            content=task,
            usage_metadata={
                "input_tokens": len(task),
                "output_tokens": 1,
                "total_tokens": len(task) + 1,
            },
        )

    model.ainvoke = AsyncMock(side_effect=respond)
    agent = create_agent(
        model,
        tokenizer=Characters(),
        max_input_tokens=12000,
        middlewares=[StorageMiddleware(storage_root=tmp_path, tokenizer=Characters())],
    )

    async def run(task: str) -> AgentState:
        return await agent.ainvoke(create_initial_state(history(task)))

    results = await asyncio.gather(run("aa"), run("bbb"))
    assert all("usage" not in s for s in results)
    replies = [s["messages"][-1] for s in results]
    assert [
        m.usage_metadata["input_tokens"]
        for m in replies
        if isinstance(m, AIMessage) and m.usage_metadata
    ] == [2, 3]
    assert [s["messages"][-1].content for s in results] == ["aa", "bbb"]
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_pending_parallel_calls_are_preserved() -> None:
    messages = history()
    messages[3:4] = [
        AIMessage(
            content="", tool_calls=[{"id": key, "name": "lookup", "args": {}} for key in ("a", "b")]
        ),
        ToolMessage(content="data", tool_call_id="b"),
    ]
    model = MagicMock()
    model.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
    await create_agent(model, tokenizer=Characters()).ainvoke(messages)
    model.ainvoke.assert_awaited_once_with(messages)
