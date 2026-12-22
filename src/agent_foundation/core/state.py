from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, NotRequired, TypedDict

from langchain_core.messages import BaseMessage

AgentStatus = Literal[
    "pending",
    "running",
    "completed",
    "failed",
]


class ExecutionStatus(StrEnum):
    """Terminal status returned by the public synchronous runtime API."""

    COMPLETED = "completed"
    FAILED = "failed"
    MAX_MODEL_CALLS_EXCEEDED = "max_model_calls_exceeded"


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Result of an independent synchronous agent invocation."""

    messages: list[BaseMessage]
    model_calls: int
    status: ExecutionStatus
    error: str | None = None


class Todo(TypedDict):
    """任务计划。"""

    content: str
    status: Literal[
        "pending",
        "in_progress",
        "completed",
    ]


class AgentState(TypedDict):
    """Agent 运行状态。"""

    messages: list[BaseMessage]
    iteration: int
    status: AgentStatus
    error: str | None

    todos: NotRequired[list[Todo]]
    extensions: dict[str, object]


def create_initial_state(
    messages: list[BaseMessage],
) -> AgentState:

    return {
        "messages": [message.model_copy(deep=True) for message in messages],
        "iteration": 0,
        "status": "pending",
        "error": None,
        "extensions": {},
    }
