import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agent_foundation import create_agent, create_initial_state
from agent_foundation.core.exceptions import ContextBudgetError
from agent_foundation.middleware.storage import StorageMiddleware


async def test_batch_concurrency_and_order() -> None:
    release = asyncio.Event()
    active = peak = 0
    finished: list[str] = []

    async def respond(messages: list[BaseMessage]) -> AIMessage:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        value = str(messages[0].content)
        if value == "first":
            await release.wait()
        else:
            await asyncio.sleep(0)
            release.set()
        finished.append(value)
        active -= 1
        return AIMessage(content=value)

    agent = create_agent(MagicMock(profile=None, ainvoke=AsyncMock(side_effect=respond)))
    original = create_initial_state([HumanMessage(content="first")])
    inputs = [original, [HumanMessage(content="second")], [HumanMessage(content="third")]]
    results = await asyncio.wait_for(agent.abatch(inputs, max_concurrency=2), timeout=5)
    assert peak == 2
    assert finished[0] == "second"
    assert [s["messages"][-1].content for s in results] == ["first", "second", "third"]
    assert original["iteration"] == 0 and len(original["messages"]) == 1
    assert len({id(s["extensions"]) for s in results}) == 3


async def test_batch_errors_and_empty_inputs() -> None:
    model = MagicMock(profile=None, ainvoke=AsyncMock(side_effect=ValueError("model failed")))
    agent = create_agent(model, max_input_tokens=100)
    assert await agent.abatch([]) == []
    for limit in (0, -1):
        with pytest.raises(ValueError, match="max_concurrency"):
            await agent.abatch([], max_concurrency=limit)
    oversized = [HumanMessage(content="long " * 500)]
    with pytest.raises(ContextBudgetError):
        await agent.abatch([oversized])
    failed, error = await agent.abatch(
        [[HumanMessage(content="hi")], oversized], return_exceptions=True
    )
    assert failed["status"] == "failed"
    assert failed["error"] == "model failed"
    assert isinstance(error, ContextBudgetError)
    model.ainvoke.assert_awaited_once()


async def test_batch_offloading_isolation(tmp_path: Path) -> None:
    barrier = asyncio.Barrier(2)
    files: dict[str, str] = {}

    def lookup(value: str) -> str:
        """Return a long result."""
        return value * 500

    async def respond(messages: list[BaseMessage]) -> AIMessage:
        value = str(next(m.content for m in messages if isinstance(m, HumanMessage)))
        last = messages[-1]
        if not isinstance(last, ToolMessage):
            return AIMessage(
                content="", tool_calls=[{"name": "lookup", "args": {"value": value}, "id": value}]
            )
        file_id = json.loads(str(last.content))["file_id"]
        files[value] = file_id
        await barrier.wait()
        assert (tmp_path / f"{file_id}.txt").read_text(encoding="utf-8") == lookup(value)
        assert len(list(tmp_path.glob("*.txt"))) == 2
        await barrier.wait()
        return AIMessage(content=value)

    model = MagicMock(profile=None, ainvoke=AsyncMock(side_effect=respond))
    model.bind_tools.return_value = model
    storage = StorageMiddleware(storage_root=tmp_path, max_tool_tokens=5)
    agent = create_agent(model, tools=[lookup], middlewares=[storage])
    results = await asyncio.wait_for(
        agent.abatch([[HumanMessage(content=value)] for value in ("one", "two")]), timeout=5
    )
    assert [s["status"] for s in results] == ["completed", "completed"]
    assert len(set(files.values())) == 2
    assert not list(tmp_path.iterdir())
