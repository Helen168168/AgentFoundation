from collections.abc import Sequence

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import ToolCall

from agent_foundation.core.state import AgentState
from agent_foundation.core.tool_executor import ToolLike
from agent_foundation.middleware.base_interface import AgentMiddleware


class MiddlewareManager:
    """统一管理及调度中间件。"""

    def __init__(
        self,
        middlewares: Sequence[AgentMiddleware] = (),
    ) -> None:

        self._middlewares = tuple(middlewares)

    def initialize_state(
        self,
        state: AgentState,
    ) -> None:

        for middleware in self._middlewares:
            middleware.initialize_state(state)

    def collect_tools(
        self,
        state: AgentState,
    ) -> list[ToolLike]:

        tools: list[ToolLike] = []

        for middleware in self._middlewares:
            tools.extend(middleware.get_tools(state))

        return tools

    def build_system_prompt(
        self,
        base_prompt: str,
    ) -> str:

        prompts = [base_prompt]

        for middleware in self._middlewares:
            prompt = middleware.get_system_prompt()

            if prompt:
                prompts.append(prompt)

        return "\n\n".join(prompt for prompt in prompts if prompt)

    async def before_agent(
        self,
        state: AgentState,
    ) -> None:

        for middleware in self._middlewares:
            await middleware.before_agent(state)

    async def after_agent(
        self,
        state: AgentState,
    ) -> None:

        for middleware in reversed(self._middlewares):
            await middleware.after_agent(state)

    async def before_model(
        self,
        state: AgentState,
    ) -> None:

        for middleware in self._middlewares:
            await middleware.before_model(state)

    async def after_model(
        self,
        state: AgentState,
        result: AIMessage,
    ) -> None:

        for middleware in reversed(self._middlewares):
            await middleware.after_model(state, result)

    async def before_tool(
        self,
        state: AgentState,
        tool_call: ToolCall,
    ) -> None:

        for middleware in self._middlewares:
            await middleware.before_tool(
                state,
                tool_call,
            )

    async def after_tool(
        self,
        state: AgentState,
        tool_call: ToolCall,
        result: ToolMessage,
    ) -> None:

        for middleware in reversed(self._middlewares):
            await middleware.after_tool(
                state,
                tool_call,
                result,
            )

    async def transform_tool_result(
        self,
        state: AgentState,
        tool_call: ToolCall,
        result: ToolMessage,
    ) -> ToolMessage:

        for middleware in reversed(self._middlewares):
            result = await middleware.transform_tool_result(
                state,
                tool_call,
                result,
            )

        return result
