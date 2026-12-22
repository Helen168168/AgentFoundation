import asyncio

from langchain_core.messages import BaseMessage, SystemMessage

from agent_foundation.core.state import (
    AgentState,
    ExecutionResult,
    ExecutionStatus,
    create_initial_state,
)
from agent_foundation.core.tool_executor import ToolExecutor
from agent_foundation.models.model_adapter import ModelAdapter


class AgentRuntime:
    """Execute the model-tool-model agent loop."""

    def __init__(
        self,
        model_adapter: ModelAdapter,
        tool_executor: ToolExecutor,
        system_prompt: str = "",
        max_model_calls: int = 10,
    ) -> None:
        if max_model_calls <= 0:
            raise ValueError("max_model_calls must be greater than 0")

        self._model_adapter = model_adapter
        self._tool_executor = tool_executor
        self._system_prompt = system_prompt
        self._max_model_calls = max_model_calls

    def invoke(self, messages: list[BaseMessage]) -> ExecutionResult:
        """Run the agent synchronously with an isolated message history."""

        state = asyncio.run(self.ainvoke(create_initial_state(messages)))
        reached_limit = (
            state["status"] == "failed"
            and state["iteration"] >= self._max_model_calls
            and state["error"] == "超过最大模型调用次数"
        )

        if state["status"] == "completed":
            status = ExecutionStatus.COMPLETED
            error = None
        elif reached_limit:
            status = ExecutionStatus.MAX_MODEL_CALLS_EXCEEDED
            error = f"Reached maximum model calls ({self._max_model_calls})"
        else:
            status = ExecutionStatus.FAILED
            error = state["error"]

        return ExecutionResult(
            messages=state["messages"],
            model_calls=state["iteration"],
            status=status,
            error=error,
        )

    async def ainvoke(self, state: AgentState) -> AgentState:
        """Run the complete agent loop without mutating the input state."""

        current_state = create_initial_state(state["messages"])
        current_state["status"] = "running"

        try:
            while True:
                if current_state["iteration"] >= self._max_model_calls:
                    raise RuntimeError("超过最大模型调用次数")

                messages = list(current_state["messages"])
                if self._system_prompt:
                    messages.insert(0, SystemMessage(content=self._system_prompt))

                tools = self._tool_executor.get_tools()
                current_state["iteration"] += 1
                result = await self._model_adapter.ainvoke(messages=messages, tools=tools)
                current_state["messages"].append(result)

                if result.invalid_tool_calls:
                    raise RuntimeError("Model returned invalid tool calls")

                if not result.tool_calls:
                    current_state["status"] = "completed"
                    return current_state

                for tool_call in result.tool_calls:
                    tool_message = await self._tool_executor.execute(tool_call)
                    current_state["messages"].append(tool_message)
        except Exception as exc:
            current_state["status"] = "failed"
            current_state["error"] = str(exc)
            return current_state
