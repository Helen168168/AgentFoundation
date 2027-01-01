"""Integration tests for the complete model-tool-model loop."""

import json
from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_foundation import ExecutionStatus, create_agent
from agent_foundation.core.exceptions import ContextBudgetError


class ScriptedChatModel(BaseChatModel):
    responses: list[Exception | AIMessage]
    bindings: int = 0
    received_messages: list[list[BaseMessage]] = []
    bound_tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":
        self.bound_tool_names = [tool.name for tool in tools]
        self.bindings += 1
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.received_messages.append(list(messages))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return ChatResult(generations=[ChatGeneration(message=response)])


def lookup_rule(topic: str) -> str:
    """Look up an architecture rule."""
    return f"Rule for {topic}"


@pytest.mark.asyncio
async def test_declarative_subagent_execution() -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {"subagent_type": "reviewer", "description": "审查代码"},
                        "id": "call_001",
                    }
                ],
            ),
            AIMessage(content="子 Agent 执行完成"),
            AIMessage(content="汇总完成"),
        ]
    )
    agent = create_agent(
        model=model,
        subagents=[{"name": "reviewer", "description": "代码审查", "system_prompt": "你是审查员"}],
    )
    state = await agent.ainvoke([HumanMessage(content="请委派任务")])
    assert state["status"] == "completed"
    assert state["iteration"] == 2
    assert [m.content for m in model.received_messages[1]] == ["你是审查员", "审查代码"]
    result = state["messages"][-2]
    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "call_001"
    assert isinstance(result.content, str)
    assert json.loads(result.content) == {
        "subagent": "reviewer",
        "status": "completed",
        "iteration": 1,
        "error": None,
        "result": "子 Agent 执行完成",
    }
    assert state["messages"][-1].content == "汇总完成"


def test_agent_loop_dispatches_tool_and_returns_final_answer() -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "lookup_rule", "args": {"topic": "API"}, "id": "tool-42"}],
            ),
            AIMessage(content="The API layer follows the rule."),
        ]
    )
    agent = create_agent(model, [lookup_rule], system_prompt="Review architecture.")
    state = agent.invoke([HumanMessage(content="Review this change")])
    assert state.status is ExecutionStatus.COMPLETED
    assert state.model_calls == 2
    tool_message = next(message for message in state.messages if isinstance(message, ToolMessage))
    assert tool_message.tool_call_id == "tool-42"
    assert tool_message.content == "Rule for API"
    assert isinstance(model.received_messages[1][-1], ToolMessage)


def test_agent_loop_stops_at_model_call_limit() -> None:
    repeated_call = AIMessage(
        content="",
        tool_calls=[{"name": "lookup_rule", "args": {"topic": "API"}, "id": "loop"}],
    )
    model = ScriptedChatModel(responses=[repeated_call, repeated_call])
    agent = create_agent(model, [lookup_rule], max_model_calls=2)
    state = agent.invoke([HumanMessage(content="Loop")])
    assert state.status is ExecutionStatus.MAX_MODEL_CALLS_EXCEEDED
    assert state.model_calls == 2
    assert state.error == "Reached maximum model calls (2)"


def test_separate_invocations_do_not_share_state() -> None:
    model = ScriptedChatModel(
        responses=[AIMessage(content="first answer"), AIMessage(content="second answer")]
    )
    agent = create_agent(model)
    first = agent.invoke([HumanMessage(content="first")])
    second = agent.invoke([HumanMessage(content="second")])
    assert first.model_calls == second.model_calls == 1
    assert first.messages[0].content == "first"
    assert second.messages[0].content == "second"


def test_fallbacks_share_tools_and_count_one_round() -> None:
    primary = ScriptedChatModel(responses=[TimeoutError(), AIMessage(content="done")])
    first = ScriptedChatModel(responses=[ConnectionError()])
    second = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "lookup_rule", "args": {"topic": "API"}, "id": "a"}],
            )
        ]
    )
    agent = create_agent(primary, [lookup_rule], fallback_models=[first, second], max_model_calls=2)
    result = agent.invoke([HumanMessage(content="Review")])
    assert result.status == ExecutionStatus.COMPLETED
    assert result.model_calls == 2
    assert result.messages[-1].content == "done"
    assert len(primary.received_messages) == 2
    assert first.received_messages == second.received_messages == primary.received_messages[:1]
    assert [m.tool_call_id for m in result.messages if isinstance(m, ToolMessage)] == ["a"]
    for candidate in (primary, first, second):
        assert candidate.bound_tool_names == ["lookup_rule"]
        assert candidate.bindings == 1


@pytest.mark.parametrize("error", [ValueError("invalid"), AIMessage(content="ok")])
def test_no_unnecessary_fallback(error: ValueError | AIMessage) -> None:
    primary = ScriptedChatModel(responses=[error])
    backup = ScriptedChatModel(responses=[])
    result = create_agent(primary, fallback_models=[backup]).invoke([HumanMessage(content="hi")])
    assert result.status == (
        ExecutionStatus.FAILED if isinstance(error, ValueError) else ExecutionStatus.COMPLETED
    )
    assert not backup.received_messages


def test_custom_fallback_exception_and_exhaustion() -> None:
    primary = ScriptedChatModel(responses=[OSError("offline")])
    backup = ScriptedChatModel(responses=[OSError("offline too")])
    agent = create_agent(primary, fallback_models=[backup], fallback_exceptions=(OSError,))
    result = agent.invoke([HumanMessage(content="hi")])
    assert result.status == ExecutionStatus.FAILED
    assert result.model_calls == 1
    assert len(backup.received_messages) == 1


def test_fallback_budget_before_binding() -> None:
    primary = ScriptedChatModel(responses=[])
    backup = ScriptedChatModel(responses=[], profile={"max_input_tokens": 1})
    agent = create_agent(primary, [lookup_rule], fallback_models=[backup])
    with pytest.raises(ContextBudgetError):
        agent.invoke([HumanMessage(content="hi")])
    assert primary.bindings == backup.bindings == 0


def test_incompatible_fallback_tools() -> None:
    primary = ScriptedChatModel(responses=[])
    backup = ScriptedChatModel(responses=[], profile={"tool_calling": False})
    agent = create_agent(primary, [lookup_rule], fallback_models=[backup])
    result = agent.invoke([HumanMessage(content="hi")])
    assert result.status == ExecutionStatus.FAILED
    assert result.error and "工具调用" in result.error
    assert primary.bindings == backup.bindings == 0
