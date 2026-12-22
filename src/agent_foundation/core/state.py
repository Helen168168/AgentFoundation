from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, TypedDict

from langchain_core.messages import BaseMessage

AgentStatus = Literal[
    "pending",
    "running",
    "completed",
    "failed",
]


class ExecutionStatus(StrEnum):
    """Terminal status returned by the public runtime API."""

    COMPLETED = "completed"
    FAILED = "failed"
    MAX_MODEL_CALLS_EXCEEDED = "max_model_calls_exceeded"


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Result of an independent agent invocation."""

    messages: list[BaseMessage]
    model_calls: int
    status: ExecutionStatus
    error: str | None = None


class AgentState(TypedDict):
    """Agent 核心运行状态。"""

    messages: list[BaseMessage]
    iteration: int
    status: AgentStatus
    error: str | None


def create_initial_state(
    messages: list[BaseMessage],
) -> AgentState:
    """创建独立的 Agent 初始状态。"""

    return {
        "messages": list(messages),
        "iteration": 0,
        "status": "pending",
        "error": None,
    }
