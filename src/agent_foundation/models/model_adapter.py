from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel, ModelProfile
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool


class ModelAdapter:
    """模型适配器。"""

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    @property
    def profile(self) -> ModelProfile:
        """读取模型声明的能力，缺失字段表示未知。"""
        profile = self._model.profile
        return profile if isinstance(profile, dict) else {}

    def bind_tools(
        self,
        tools: Sequence[BaseTool],
    ) -> Runnable[Any, BaseMessage]:
        """绑定工具，返回可调用的模型实例。"""

        if not tools:
            return self._model

        return self._model.bind_tools(tools)

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        tools: Sequence[BaseTool] = (),
    ) -> AIMessage:
        """异步调用模型。"""

        model = self.bind_tools(tools)

        result = await model.ainvoke(messages)

        if not isinstance(result, AIMessage):
            raise TypeError(f"Expected AIMessage, got {type(result).__name__}")

        return result
