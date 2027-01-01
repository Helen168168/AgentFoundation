from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel, ModelProfile
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool


class ModelAdapter:
    """模型适配器。"""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        fallback_models: Sequence[BaseChatModel] = (),
        fallback_exceptions: tuple[type[Exception], ...] = (TimeoutError, ConnectionError),
    ) -> None:
        self._model = model
        self._fallbacks = tuple(ModelAdapter(candidate) for candidate in fallback_models)
        self._fallback_exceptions = fallback_exceptions

    @property
    def profile(self) -> ModelProfile:
        """读取模型声明的能力，缺失字段表示未知。"""
        profile = self._model.profile
        return profile if isinstance(profile, dict) else {}

    @property
    def fallback_profiles(self) -> tuple[ModelProfile, ...]:
        return tuple(candidate.profile for candidate in self._fallbacks)

    def bind_tools(
        self,
        tools: Sequence[BaseTool],
    ) -> Runnable[Any, BaseMessage]:
        """绑定工具，返回可调用的模型实例。"""

        if not tools:
            return self._model

        return self._model.bind_tools(tools)

    def build_runnable(self, tools: Sequence[BaseTool]) -> Runnable[Any, BaseMessage]:
        """绑定本次执行的工具后，按配置顺序组装备用模型。"""
        if not self._fallbacks:
            return self.bind_tools(tools)
        if tools and any(
            profile.get("tool_calling") is False
            for profile in (self.profile, *self.fallback_profiles)
        ):
            raise ValueError("主备模型必须支持当前工具调用")
        primary = self.bind_tools(tools)
        return primary.with_fallbacks(
            [candidate.bind_tools(tools) for candidate in self._fallbacks],
            exceptions_to_handle=self._fallback_exceptions,
        )

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        tools: Sequence[BaseTool] = (),
        *,
        runnable: Runnable[Any, BaseMessage] | None = None,
    ) -> AIMessage:
        """异步调用模型。"""

        model = runnable if runnable is not None else self.build_runnable(tools)

        result = await model.ainvoke(messages)

        if not isinstance(result, AIMessage):
            raise TypeError(f"Expected AIMessage, got {type(result).__name__}")

        return result
