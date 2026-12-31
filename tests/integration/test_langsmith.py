import asyncio
import json
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langsmith import Client, tracing_context
from langsmith.schemas import LangSmithInfo

from agent_foundation.core.state import AgentState, create_initial_state
from agent_foundation.factory import create_agent


def lookup(value: str) -> str:
    """Return a value."""
    return value


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Client, "info", LangSmithInfo())
    for key in (
        "OPENAI_API_BASE",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "LANGSMITH_GATEWAY_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", uuid4().hex)


@pytest.mark.usefixtures("gateway")
@pytest.mark.parametrize("batch", [False, True])
async def test_execution_traces(batch: bool) -> None:
    barrier = asyncio.Barrier(2)

    async def respond(request: httpx.Request) -> httpx.Response:
        await barrier.wait()
        messages = json.loads(request.content)["messages"]
        value = messages[0]["content"]
        message: dict[str, Any] = {"role": "assistant", "content": value}
        if messages[-1]["role"] != "tool":
            message["tool_calls"] = [
                {
                    "type": "function",
                    "id": value,
                    "function": {"name": "lookup", "arguments": json.dumps({"value": value})},
                }
            ]
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                    "prompt_tokens_details": {"cached_tokens": 4},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        model = ChatOpenAI(model="gpt-4o", http_async_client=http, max_retries=0)
        agent = create_agent(model, tools=[lookup])

        async def run(value: str) -> AgentState:
            return await agent.ainvoke(create_initial_state([HumanMessage(content=value)]))

        with (
            patch.object(Client, "create_run") as create,
            patch.object(Client, "update_run") as update,
            tracing_context(enabled=True, client=Client(auto_batch_tracing=False)),
        ):
            if batch:
                states = await asyncio.wait_for(
                    agent.abatch([[HumanMessage(content=value)] for value in ("one", "two")]),
                    timeout=10,
                )
            else:
                states = await asyncio.wait_for(asyncio.gather(run("one"), run("two")), timeout=10)
        assert [s["status"] for s in states] == ["completed", "completed"]
        starts = [call.kwargs for call in create.call_args_list]
        ends = {call.kwargs["run_id"]: call.kwargs for call in update.call_args_list}
        roots = [r for r in starts if r["name"] == "AgentRuntime"]
        assert len({r["trace_id"] for r in roots}) == 2
        for root in roots:
            children = [r for r in starts if r.get("parent_run_id") == root["id"]]
            assert sorted(r["run_type"] for r in children) == ["llm", "llm", "tool"]
            assert all(r["trace_id"] == root["trace_id"] for r in children)
            for child in children:
                if child["run_type"] == "llm":
                    output = ends[child["id"]]["outputs"]["generations"][0][0]
                    usage = output["message"]["kwargs"]["usage_metadata"]
                    assert usage["input_tokens"] == 10
                    assert usage["output_tokens"] == 2
                    assert usage["input_token_details"]["cache_read"] == 4


@pytest.mark.usefixtures("gateway")
@pytest.mark.parametrize("status", [402, 429, 503])
async def test_gateway_failure(status: int) -> None:
    calls = []

    def reject(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(status, json={"error": {"message": "blocked"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(reject)) as http:
        model = ChatOpenAI(model="gpt-4o", http_async_client=http, max_retries=0)
        with tracing_context(enabled=False):
            state = await create_agent(model).ainvoke(create_initial_state([HumanMessage("hi")]))
    assert calls == ["gateway.smith.langchain.com"]
    assert state["status"] == "failed"
    assert str(status) in str(state["error"])


@pytest.mark.parametrize("failure", [None, "create_run", "update_run"])
async def test_optional_tracing(failure: str | None) -> None:
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langsmith import get_current_run_tree

    model = FakeListChatModel(responses=["ok", "unexpected replay"])
    with (
        patch.object(Client, "create_run") as create,
        patch.object(Client, "update_run") as update,
        tracing_context(enabled=bool(failure), client=Client(auto_batch_tracing=False)),
    ):
        if failure:
            target = create if failure == "create_run" else update
            target.side_effect = ConnectionError("offline")
        state = await create_agent(model).ainvoke(create_initial_state([HumanMessage("hi")]))
        assert get_current_run_tree() is None
        if failure:
            assert target.called
        else:
            create.assert_not_called()
            update.assert_not_called()
    assert state["status"] == "completed"
    assert state["iteration"] == 1
    assert state["messages"][-1].content == "ok"
    assert model.i == 1


async def test_trace_context_failure_does_not_replay_model() -> None:
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    model = FakeListChatModel(responses=["ok", "unexpected replay"])
    with (
        tracing_context(enabled=False),
        patch("agent_foundation.models.token_counter.tracing_is_enabled", return_value=True),
        patch("agent_foundation.models.token_counter.tracing_context", side_effect=RuntimeError),
    ):
        state = await create_agent(model).ainvoke(create_initial_state([HumanMessage("hi")]))
    assert state["status"] == "completed"
    assert model.i == 1


@pytest.mark.parametrize("failure", ["enter", "end", "exit"])
async def test_trace_failure_preserves_execution(failure: str) -> None:
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langsmith.utils import tracing_is_enabled

    model = FakeListChatModel(responses=["ok", "unexpected replay"])
    with (
        tracing_context(enabled=False, client=Client(auto_batch_tracing=False)),
        patch("agent_foundation.models.token_counter.tracing_is_enabled", return_value=True),
        patch("agent_foundation.models.token_counter.trace") as trace,
        patch.object(Client, "create_run"),
        patch.object(Client, "update_run"),
    ):
        manager = trace.return_value
        target = {
            "enter": manager.__enter__,
            "end": manager.__enter__.return_value.end,
            "exit": manager.__exit__,
        }[failure]
        target.side_effect = ConnectionError("offline")
        state = await create_agent(model).ainvoke(create_initial_state([HumanMessage("hi")]))
        target.assert_called_once()
        assert not tracing_is_enabled()
    assert state["status"] == "completed"
    assert state["iteration"] == model.i == 1
