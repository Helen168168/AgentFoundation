from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel

from agent_foundation.core.runtime import AgentRuntime
from agent_foundation.core.tool_executor import (
    ToolExecutor,
    ToolLike,
)
from agent_foundation.models.model_adapter import ModelAdapter


def create_agent(
    model: BaseChatModel,
    tools: Sequence[ToolLike] = (),
    system_prompt: str = "",
    max_model_calls: int = 10,
) -> AgentRuntime:
    """创建 Agent 实例。"""

    model_adapter = ModelAdapter(model)

    tool_executor = ToolExecutor(tools)

    return AgentRuntime(
        model_adapter=model_adapter,
        tool_executor=tool_executor,
        system_prompt=system_prompt,
        max_model_calls=max_model_calls,
    )
