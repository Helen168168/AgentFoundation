import logging

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import ToolCall

from agent_foundation.core.state import AgentState
from agent_foundation.middleware.base_interface import AgentMiddleware

logger = logging.getLogger("agent_foundation")


class LoggingMiddleware(AgentMiddleware):
    async def before_agent(
        self,
        state: AgentState,
    ) -> None:

        logger.info("Agent 开始执行")

    async def after_agent(
        self,
        state: AgentState,
    ) -> None:

        logger.info(
            "Agent 执行结束：status=%s, iteration=%s",
            state["status"],
            state["iteration"],
        )

    async def before_model(
        self,
        state: AgentState,
    ) -> None:

        logger.info(
            "开始调用模型：iteration=%s",
            state["iteration"] + 1,
        )

    async def after_model(
        self,
        state: AgentState,
        result: AIMessage,
    ) -> None:

        logger.info(
            "模型调用完成：tool_calls=%s",
            len(result.tool_calls),
        )

    async def before_tool(
        self,
        state: AgentState,
        tool_call: ToolCall,
    ) -> None:

        logger.info(
            "开始执行工具：%s",
            tool_call["name"],
        )

    async def after_tool(
        self,
        state: AgentState,
        tool_call: ToolCall,
        result: ToolMessage,
    ) -> None:

        logger.info(
            "工具执行完成：%s, status=%s",
            tool_call["name"],
            result.status,
        )
