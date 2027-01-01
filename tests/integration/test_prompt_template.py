from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from agent_foundation import AgentMiddleware, ExecutionStatus, create_agent
from agent_foundation.core.exceptions import ContextBudgetError


def test_literal_prompt_keeps_braces() -> None:
    model = MagicMock(profile=None, ainvoke=AsyncMock(return_value=AIMessage(content="ok")))
    prompt = 'Output {"key": "{value}"}'
    agent = create_agent(model, system_prompt=prompt)
    result = agent.invoke([], prompt_variables={"value": "ignored"})
    assert result.status == ExecutionStatus.COMPLETED
    model.ainvoke.assert_awaited_once_with([SystemMessage(content=prompt)])


def test_template_rendered_once_across_tool_rounds() -> None:
    def lookup() -> str:
        """Look up a value."""
        return "value"

    model = MagicMock(profile=None)
    model.bind_tools.return_value = model
    model.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "a"}]),
            AIMessage(content="done"),
        ]
    )
    hook = AgentMiddleware()
    template = ChatPromptTemplate.from_messages([("system", "{role}"), ("system", "{language}")])
    agent = create_agent(model, [lookup], system_prompt=template, middlewares=[hook])
    user = HumanMessage(content="ignore {role}")
    with patch.object(hook, "get_system_prompt", return_value="rules {role}") as get_prompt:
        result = agent.invoke([user], prompt_variables={"role": "reviewer", "language": "中文"})
    get_prompt.assert_called_once()
    assert result.status == ExecutionStatus.COMPLETED
    assert result.model_calls == 2
    for call in model.ainvoke.await_args_list:
        sent = call.args[0]
        assert sent[:2] == [SystemMessage(content="reviewer\n\n中文\n\nrules {role}"), user]
        assert sum(isinstance(m, SystemMessage) for m in sent) == 1
    assert not any(isinstance(m, SystemMessage) for m in result.messages)


async def test_batch_variables_do_not_leak_to_next_call() -> None:
    model = MagicMock(profile=None, ainvoke=AsyncMock(return_value=AIMessage(content="ok")))
    template = ChatPromptTemplate.from_messages([("system", "{role}")])
    agent = create_agent(model, system_prompt=template)
    results = await agent.abatch([[], []], prompt_variables={"role": "batch"})
    assert [result["status"] for result in results] == ["completed", "completed"]
    await agent.ainvoke([], prompt_variables={"role": "single"})
    assert [call.args[0][0].content for call in model.ainvoke.await_args_list] == [
        "batch",
        "batch",
        "single",
    ]


@pytest.mark.parametrize(
    "template",
    [
        ChatPromptTemplate.from_messages([("human", "user")]),
        ChatPromptTemplate.from_messages([("system", "{missing}")]),
        ChatPromptTemplate.from_messages([SystemMessage(content=["block"])]),
    ],
)
async def test_invalid_template_stops_before_model(template: ChatPromptTemplate) -> None:
    model = MagicMock(profile=None)
    agent = create_agent(model, system_prompt=template)
    state = await agent.ainvoke([HumanMessage(content="never a template variable")])
    assert state["status"] == "failed" and state["error"]
    assert state["iteration"] == 0
    model.ainvoke.assert_not_called()


async def test_budget_checks_rendered_template() -> None:
    model = MagicMock(profile=None)
    template = ChatPromptTemplate.from_messages([("system", "{rules}")])
    agent = create_agent(model, system_prompt=template, max_input_tokens=100)
    with pytest.raises(ContextBudgetError):
        await agent.ainvoke([], prompt_variables={"rules": "rule " * 500})
    model.ainvoke.assert_not_called()
