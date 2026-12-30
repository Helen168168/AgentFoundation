"""Integration tests for the complete model-tool-model loop."""

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_foundation import ExecutionStatus, create_agent


class ScriptedChatModel(BaseChatModel):
    responses: list[AIMessage]
    received_messages: list[list[BaseMessage]] = []
    bound_tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":
        self.bound_tool_names = [tool.name for tool in tools]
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
        return ChatResult(generations=[ChatGeneration(message=response)])


def lookup_rule(topic: str) -> str:
    """Look up an architecture rule."""
    return f"Rule for {topic}"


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
