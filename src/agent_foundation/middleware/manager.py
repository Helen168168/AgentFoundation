import logging
from collections.abc import Mapping, Sequence

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.prompts import ChatPromptTemplate

from agent_foundation.core.state import AgentState
from agent_foundation.core.tool_executor import ToolLike
from agent_foundation.middleware.base_interface import AgentMiddleware

logger = logging.getLogger("agent_foundation")


class MiddlewareManager:
    """统一管理及调度中间件。"""

    def __init__(
        self,
        middlewares: Sequence[AgentMiddleware] = (),
    ) -> None:

        self._middlewares = tuple(middlewares)
        self._initialized_middlewares: list[AgentMiddleware] = []

    def collect_tools(
        self,
        state: AgentState,
    ) -> list[ToolLike]:

        tools: list[ToolLike] = []

        for middleware in self._middlewares:
            try:
                tools.extend(middleware.get_tools(state))

            except Exception:
                logger.exception(
                    "Middleware 工具收集失败：%s",
                    type(middleware).__name__,
                )

        return tools

    def build_system_prompt(
        self,
        base_prompt: str | ChatPromptTemplate,
        variables: Mapping[str, object] | None = None,
    ) -> str:
        """仅用显式传入的可信变量渲染系统模板，普通字符串保持原样。"""
        prompts: list[str] = []
        if isinstance(base_prompt, ChatPromptTemplate):
            for message in base_prompt.format_messages(**(variables or {})):
                if not isinstance(message, SystemMessage) or not isinstance(message.content, str):
                    raise ValueError("系统模板仅允许文本 SystemMessage")
                prompts.append(message.content)
        else:
            prompts.append(base_prompt)

        for middleware in self._middlewares:
            try:
                prompt = middleware.get_system_prompt()
                if prompt:
                    prompts.append(prompt)
            except Exception:
                logger.exception(
                    "Middleware 提示词收集失败：%s",
                    type(middleware).__name__,
                )
        return "\n\n".join(prompt for prompt in prompts if prompt)

    async def before_agent(
        self,
        state: AgentState,
    ) -> None:

        for middleware in self._middlewares:
            await middleware.before_agent(state)
            self._initialized_middlewares.append(middleware)

    async def before_model(
        self,
        state: AgentState,
    ) -> None:
        for middleware in self._middlewares:
            await middleware.before_model(state)

    async def after_model(self, state: AgentState, result: AIMessage) -> None:
        for middleware in reversed(self._middlewares):
            await middleware.after_model(state, result)

    async def after_agent(
        self,
        state: AgentState,
    ) -> list[Exception]:

        errors: list[Exception] = []

        for middleware in reversed(self._initialized_middlewares):
            try:
                await middleware.after_agent(state)

            except Exception as exc:
                errors.append(exc)

                logger.exception(
                    "Middleware 清理失败：%s",
                    type(middleware).__name__,
                )

        self._initialized_middlewares.clear()

        return errors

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
