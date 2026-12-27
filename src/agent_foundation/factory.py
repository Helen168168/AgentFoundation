from collections.abc import Mapping, Sequence

from langchain_core.language_models import BaseChatModel

from agent_foundation.core.runtime import AgentRuntime
from agent_foundation.core.tool_executor import (
    ToolExecutor,
    ToolLike,
)
from agent_foundation.middleware.base_interface import AgentMiddleware
from agent_foundation.middleware.context import ContextMiddleware
from agent_foundation.middleware.logging import LoggingMiddleware
from agent_foundation.middleware.model_limit import (
    ModelLimitMiddleware,
)
from agent_foundation.middleware.offloading import (
    OffloadingMiddleware,
)
from agent_foundation.middleware.planning import PlanningMiddleware
from agent_foundation.middleware.subagent import (
    SubagentMiddleware,
    SubagentSpec,
)
from agent_foundation.models.model_adapter import ModelAdapter


def create_agent(
    model: BaseChatModel,
    tools: Sequence[ToolLike] = (),
    system_prompt: str = "",
    max_model_calls: int = 10,
    *,
    subagents: Mapping[str, SubagentSpec] | None = None,
    enable_logging: bool = False,
    enable_planning: bool = False,
    enable_context: bool = False,
    enable_offloading: bool = False,
    max_context_tokens: int = 16000,
    max_tool_tokens: int = 4000,
    middlewares: Sequence[AgentMiddleware] = (),
) -> AgentRuntime:

    agent_middlewares: list[AgentMiddleware] = []

    if enable_logging:
        agent_middlewares.append(LoggingMiddleware())

    agent_middlewares.append(
        ModelLimitMiddleware(
            max_calls=max_model_calls,
        )
    )

    if enable_planning:
        agent_middlewares.append(PlanningMiddleware())

    if subagents:
        agent_middlewares.append(SubagentMiddleware(subagents))

    if enable_context:
        agent_middlewares.append(
            ContextMiddleware(
                model=model,
                max_tokens=max_context_tokens,
            )
        )

    if enable_offloading:
        agent_middlewares.append(
            OffloadingMiddleware(
                max_tool_tokens=max_tool_tokens,
            )
        )

    agent_middlewares.extend(middlewares)

    return AgentRuntime(
        model_adapter=ModelAdapter(model),
        tool_executor=ToolExecutor(tools),
        system_prompt=system_prompt,
        max_model_calls=max_model_calls,
        middlewares=agent_middlewares,
    )
