import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from agent_foundation.core.exceptions import ContextBudgetError
from agent_foundation.models.token_counter import TokenCounter


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def encode(self, text: str) -> list[int]:
        self.calls.append(text)
        return list(range(len(text.split())))


@pytest.mark.parametrize("text", ["hello world", "你好 world", "你好", ""])
def test_text(text: str) -> None:
    tokenizer = FakeTokenizer()
    assert TokenCounter(tokenizer).count_text(text) == len(text.split())
    assert tokenizer.calls == [text]


def test_request() -> None:
    def lookup(city: str) -> str:
        """查询天气"""
        return city

    tools = [StructuredTool.from_function(lookup)]
    messages = [
        SystemMessage(content="instructions"),
        HumanMessage(content="weather"),
        AIMessage(
            content="",
            tool_calls=[{"name": "lookup", "args": {"city": "北京"}, "id": "a"}],
            response_metadata={"ignored": True},
        ),
        ToolMessage(content="sunny", tool_call_id="a"),
    ]
    tokenizer = FakeTokenizer()
    counter = TokenCounter(tokenizer)
    result = counter.estimate_input(messages, tools)
    history, definitions = tokenizer.calls
    payload = json.loads(history)
    assert [m["role"] for m in payload] == ["system", "user", "assistant", "tool"]
    assert [m["content"] for m in payload] == ["instructions", "weather", "", "sunny"]
    call = payload[2]["tool_calls"][0]
    assert call["id"] == "a"
    assert call["function"]["name"] == "lookup"
    assert json.loads(call["function"]["arguments"]) == {"city": "北京"}
    assert payload[3]["tool_call_id"] == "a"
    assert "ignored" not in history
    assert definitions.count("查询天气") == definitions.count("lookup") == 1
    tool = json.loads(definitions)[0]
    assert tool["type"] == "function"
    assert tool["function"]["parameters"]["properties"]["city"]["type"] == "string"
    # Native function arguments include a space after the JSON colon.
    assert result == 3
    assert counter.count_tools([]) == counter.count_messages([]) == 0


def test_missing() -> None:
    counter = TokenCounter()
    with pytest.raises(RuntimeError, match="tokenizer"):
        counter.count_text("hello")


def test_input_budget() -> None:
    assert TokenCounter.input_budget(max_context_tokens=100, max_output_tokens=20) == 80
    assert (
        TokenCounter.input_budget(max_context_tokens=75, max_output_tokens=20, max_input_tokens=60)
        == 55
    )
    assert TokenCounter.input_budget(max_context_tokens=100, max_input_tokens=30) == 30
    with pytest.raises(ValueError, match="positive"):
        TokenCounter.input_budget(max_context_tokens=100, max_output_tokens=100)


def test_input_boundary() -> None:
    counter = TokenCounter(FakeTokenizer())
    messages = [HumanMessage(content="hello world")]
    counter.check_input(messages, budget=2)
    with pytest.raises(ContextBudgetError, match="Input 2 tokens exceeds budget 1"):
        counter.check_input(messages, budget=1)


def test_negative_output_reservation() -> None:
    from unittest.mock import MagicMock

    from agent_foundation.core.runtime import AgentRuntime

    with pytest.raises(ValueError, match="output reservation"):
        AgentRuntime(MagicMock(), max_output_tokens=-1)
