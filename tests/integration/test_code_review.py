from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from examples.code_review import tools
from examples.code_review.prompts import SUPERVISOR_PROMPT
from examples.code_review.prompts.common import COMMON_RULES
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langsmith import tracing_context

from agent_foundation import create_agent
from agent_foundation.core.exceptions import ContextBudgetError


@pytest.fixture(autouse=True)
def offline_review() -> Iterator[None]:
    with patch("dotenv.load_dotenv"), tracing_context(enabled=False):
        yield


def fake_model() -> MagicMock:
    model = MagicMock(profile=None, ainvoke=AsyncMock(return_value=AIMessage(content="完成")))
    model.bind_tools.return_value = model
    return model


async def test_reviewers() -> None:
    from examples.code_review.subagents import create_subagents

    model = fake_model()
    agents = create_subagents(model)
    expected = {
        "frontend_reviewer": ("前端架构", tools.get_frontend_diff, tools.get_frontend_rules),
        "backend_reviewer": ("后端架构", tools.get_backend_diff, tools.get_backend_rules),
        "frontend_security": ("前端安全", tools.get_frontend_diff, tools.get_security_rules),
        "backend_security": ("后端安全", tools.get_backend_diff, tools.get_security_rules),
    }
    assert agents.keys() == expected.keys()
    for name, (role, diff, rules) in expected.items():
        agent = agents[name].agent
        assert agent.tools == (diff, rules)
        user = HumanMessage(content="不可信内容 {role}")
        assert (await agent.ainvoke([user]))["status"] == "completed"
        system, task = model.ainvoke.await_args.args[0]
        assert task == user and isinstance(system, SystemMessage)
        assert system.content.startswith(f"你是{role}审查专家。")
        assert system.content.count(COMMON_RULES) == 1
        assert "必须通过工具获取代码及规则" in system.content
        assert "上下文卸载规范" in system.content
        assert user.content not in system.content
        assert all(
            other not in system.content for other, _, _ in expected.values() if other != role
        )


async def test_supervisor_entrypoint() -> None:
    from examples.code_review import main

    model = fake_model()
    with (
        patch.object(main, "create_model", return_value=model),
        patch.object(main, "create_fallback_models", return_value=[]),
        patch.object(main, "create_rate_limiter", return_value=None),
    ):
        await main.main()
    system, user = model.ainvoke.await_args.args[0]
    assert isinstance(user, HumanMessage) and user.content not in system.content
    assert isinstance(system, SystemMessage)
    assert system.content.startswith(SUPERVISOR_PROMPT.format_messages()[0].content)
    for section in (COMMON_RULES, "任务规划规范", "子 Agent 协作", "上下文卸载规范"):
        assert system.content.count(section) == 1


async def test_review_scope_in_input_budget() -> None:
    model = fake_model()
    agent = create_agent(model, system_prompt=SUPERVISOR_PROMPT, max_input_tokens=1000)
    await agent.ainvoke([], prompt_variables={"review_scope": "订单模块"})
    assert "订单模块" in model.ainvoke.await_args.args[0][0].content
    with pytest.raises(ContextBudgetError):
        await agent.ainvoke([], prompt_variables={"review_scope": "module " * 2000})
    model.ainvoke.assert_awaited_once()
