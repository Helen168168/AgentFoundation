from collections.abc import Mapping, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from agent_foundation.core.runtime import AgentRuntime
from agent_foundation.core.tool_executor import ToolLike
from agent_foundation.middleware.base_interface import AgentMiddleware
from agent_foundation.middleware.logging import LoggingMiddleware
from agent_foundation.middleware.planning import PlanningMiddleware
from agent_foundation.middleware.storage import StorageMiddleware
from agent_foundation.middleware.subagent import (
    SubagentConfig,
    SubagentMiddleware,
    SubagentSpec,
)
from agent_foundation.models.token_counter import Tokenizer


def create_agent(
    model: BaseChatModel,
    tools: Sequence[ToolLike] = (),
    system_prompt: str | ChatPromptTemplate = "",
    max_model_calls: int = 10,
    *,
    fallback_models: Sequence[BaseChatModel] = (),
    fallback_exceptions: tuple[type[Exception], ...] = (TimeoutError, ConnectionError),
    subagents: Sequence[SubagentConfig] | Mapping[str, SubagentSpec] | None = None,
    enable_logging: bool = False,
    enable_planning: bool = False,
    enable_offloading: bool = False,
    max_input_tokens: int | None = None,
    max_context_tokens: int = 16000,
    max_output_tokens: int = 0,
    tokenizer: Tokenizer | None = None,
    max_tool_tokens: int = 4000,
    middlewares: Sequence[AgentMiddleware] = (),
) -> AgentRuntime:

    agent_middlewares: list[AgentMiddleware] = []

    if enable_logging:
        agent_middlewares.append(LoggingMiddleware())

    if enable_planning:
        agent_middlewares.append(PlanningMiddleware())

    if subagents:
        if isinstance(subagents, Mapping):
            specs = dict(subagents)
        else:
            specs = {}
            for config in subagents:
                name = config["name"]
                if not name.strip() or name in specs:
                    raise ValueError(f"Invalid or duplicate subagent name: {name!r}")
                specs[name] = SubagentSpec(
                    description=config["description"],
                    agent=create_agent(
                        model=config.get("model", model),
                        system_prompt=config["system_prompt"],
                        tools=config.get("tools", ()),
                        max_model_calls=config.get("max_model_calls", max_model_calls),
                        middlewares=config.get("middlewares", ()),
                    ),
                )
        agent_middlewares.append(SubagentMiddleware(specs))

    if enable_offloading:
        agent_middlewares.append(
            StorageMiddleware(
                max_tool_tokens=max_tool_tokens,
                tokenizer=tokenizer,
            )
        )

    agent_middlewares.extend(middlewares)

    return AgentRuntime(
        model=model,
        fallback_models=fallback_models,
        fallback_exceptions=fallback_exceptions,
        tools=tools,
        system_prompt=system_prompt,
        max_model_calls=max_model_calls,
        middlewares=agent_middlewares,
        max_input_tokens=max_input_tokens,
        max_context_tokens=max_context_tokens,
        max_output_tokens=max_output_tokens,
        tokenizer=tokenizer,
    )
