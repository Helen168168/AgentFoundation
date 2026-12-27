from langchain_core.language_models import BaseChatModel

from agent_foundation.core.state import AgentState
from agent_foundation.infrastructure.context_manager import (
    ContextManager,
)
from agent_foundation.middleware.base_interface import AgentMiddleware


class ContextMiddleware(AgentMiddleware):
    def __init__(
        self,
        model: BaseChatModel,
        max_tokens: int = 16000,
    ) -> None:

        self._context_manager = ContextManager(
            model=model,
            max_tokens=max_tokens,
        )

    async def before_model(
        self,
        state: AgentState,
    ) -> None:

        state["messages"] = await self._context_manager.compress(state["messages"])
