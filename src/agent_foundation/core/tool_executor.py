import inspect
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.tools import BaseTool, StructuredTool

ToolLike = BaseTool | Callable[..., Any]


class ToolExecutor:
    """Agent 工具执行器。"""

    def __init__(
        self,
        tools: Sequence[ToolLike] = (),
    ) -> None:
        self._tools: dict[str, BaseTool] = {}

        for tool in tools:
            self.register(tool)

    def register(self, tool: ToolLike) -> None:
        """注册工具。"""

        if isinstance(tool, BaseTool):
            registered_tool = tool
        else:
            registered_tool = self._convert_tool(tool)

        name = registered_tool.name

        if name in self._tools:
            raise ValueError(f"工具重复注册：{name}")

        self._tools[name] = registered_tool

    @staticmethod
    def _convert_tool(
        tool: Callable[..., Any],
    ) -> BaseTool:
        """将普通 Python 函数转换为结构化工具。"""

        if inspect.iscoroutinefunction(tool):
            return StructuredTool.from_function(
                coroutine=tool,
                handle_tool_error=True,
                handle_validation_error="工具参数错误，请根据参数定义重新调用。",
            )

        return StructuredTool.from_function(
            func=tool,
            handle_tool_error=True,
            handle_validation_error="工具参数错误，请根据参数定义重新调用。",
        )

    def get_tools(self) -> list[BaseTool]:
        """获取全部已注册工具。"""

        return list(self._tools.values())

    def get_tool(self, name: str) -> BaseTool:
        """根据名称获取工具。"""

        if name not in self._tools:
            raise ValueError(f"工具不存在：{name}")

        return self._tools[name]

    async def execute(
        self,
        tool_call: ToolCall,
    ) -> ToolMessage:
        """执行模型请求的工具。"""

        tool_name = tool_call["name"]
        tool_call_id = tool_call.get("id")

        if not tool_call_id:
            raise ValueError("工具调用缺少 tool_call_id")

        try:
            tool = self.get_tool(tool_name)

            # 传入完整 ToolCall，由 LangChain Core
            # 负责参数校验、异步适配及结果转换。
            result = await tool.ainvoke(tool_call)

            if isinstance(result, ToolMessage):
                return result

            return ToolMessage(
                content=str(result),
                name=tool_name,
                tool_call_id=tool_call_id,
            )

        except Exception as exc:
            # 将工具执行错误反馈给模型，
            # 允许模型调整参数或重新选择工具。
            return ToolMessage(
                content=(f"工具执行失败：{type(exc).__name__}"),
                name=tool_name,
                tool_call_id=tool_call_id,
                status="error",
            )
