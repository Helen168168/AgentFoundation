from copy import deepcopy

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)

from agent_foundation.core.exceptions import ContextBudgetError
from agent_foundation.core.state import create_initial_state
from agent_foundation.models.token_counter import InputTokenBudget


class Characters:
    def encode(self, text: str) -> range:
        return range(len(text))


@pytest.mark.parametrize("limit", [1000, 16000])
def test_context_preserves_history(limit: int) -> None:
    budget = InputTokenBudget(
        max_context_tokens=limit, max_input_tokens=None, max_output_tokens=0, tokenizer=Characters()
    )
    messages: list[BaseMessage] = [
        HumanMessage(content="原始任务"),
        AIMessage(content="历史内容" * 3000),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_data",
                    "args": {},
                    "id": "call_001",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content="最新工具结果",
            tool_call_id="call_001",
        ),
    ]

    state = create_initial_state(messages)
    original = deepcopy(state)
    if limit == 1000:
        with pytest.raises(ContextBudgetError):
            budget.prepare_input(state, "", [])
    else:
        assert budget.prepare_input(state, "", []) == messages
    assert state == original
