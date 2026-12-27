from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import ToolCall

from agent_foundation.core.state import AgentState
from agent_foundation.core.tool_executor import ToolLike


class AgentMiddleware:
    """Agent 中间件基础协议。"""

    def get_tools(
        self,
        state: AgentState,
    ) -> list[ToolLike]:
        return []

    def initialize_state(
        self,
        state: AgentState,
    ) -> None:
        pass

    def get_system_prompt(self) -> str:
        return ""

    async def before_agent(
        self,
        state: AgentState,
    ) -> None:
        pass

    async def after_agent(
        self,
        state: AgentState,
    ) -> None:
        pass

    async def before_model(
        self,
        state: AgentState,
    ) -> None:
        pass

    async def after_model(
        self,
        state: AgentState,
        result: AIMessage,
    ) -> None:
        pass

    async def before_tool(
        self,
        state: AgentState,
        tool_call: ToolCall,
    ) -> None:
        pass

    async def after_tool(
        self,
        state: AgentState,
        tool_call: ToolCall,
        result: ToolMessage,
    ) -> None:
        pass

    async def transform_tool_result(
        self,
        state: AgentState,
        tool_call: ToolCall,
        result: ToolMessage,
    ) -> ToolMessage:
        return result
