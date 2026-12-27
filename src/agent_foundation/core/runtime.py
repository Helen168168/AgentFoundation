import asyncio
import logging
from collections.abc import Sequence

from langchain_core.messages import BaseMessage, SystemMessage

from agent_foundation.core.state import (
    AgentState,
    ExecutionResult,
    ExecutionStatus,
    create_initial_state,
)
from agent_foundation.core.tool_executor import ToolExecutor
from agent_foundation.middleware.base_interface import AgentMiddleware
from agent_foundation.middleware.manager import MiddlewareManager
from agent_foundation.models.model_adapter import ModelAdapter

logger = logging.getLogger("agent_foundation")


class AgentRuntime:
    def __init__(
        self,
        model_adapter: ModelAdapter,
        tool_executor: ToolExecutor,
        system_prompt: str = "",
        max_model_calls: int = 10,
        middlewares: Sequence[AgentMiddleware] = (),
    ) -> None:

        if max_model_calls <= 0:
            raise ValueError("最大模型调用次数必须大于 0")

        self._model_adapter = model_adapter

        self._tool_executor = tool_executor

        self._system_prompt = system_prompt

        self._max_model_calls = max_model_calls

        self._middleware = MiddlewareManager(middlewares)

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

    async def ainvoke(
        self,
        state: AgentState,
    ) -> AgentState:

        # 每次执行创建独立状态。
        state = create_initial_state(state["messages"])

        state["status"] = "running"

        try:
            # 1. 初始化中间件状态
            self._middleware.initialize_state(state)

            # 2. 收集业务工具及中间件工具
            tools = [
                *self._tool_executor.get_tools(),
                *self._middleware.collect_tools(state),
            ]

            # 每次执行使用独立工具注册表。
            executor = ToolExecutor(tools)

            # 3. 组装系统提示词
            system_prompt = self._middleware.build_system_prompt(self._system_prompt)

            # 4. Agent 执行前钩子
            await self._middleware.before_agent(state)

            # 5. Agent Loop
            while True:
                # Runtime 保留硬性终止保护。
                if state["iteration"] >= self._max_model_calls:
                    raise RuntimeError("超过最大模型调用次数")

                # 6. 模型调用前
                await self._middleware.before_model(state)

                messages = list(state["messages"])

                if system_prompt:
                    messages.insert(
                        0,
                        SystemMessage(
                            content=system_prompt,
                        ),
                    )

                state["iteration"] += 1

                # 7. 调用模型
                result = await self._model_adapter.ainvoke(
                    messages=messages,
                    tools=executor.get_tools(),
                )

                state["messages"].append(result)

                # 8. 模型调用后
                await self._middleware.after_model(
                    state,
                    result,
                )

                if result.invalid_tool_calls:
                    raise RuntimeError("模型返回了无效的工具调用")

                # 9. 判断终止条件
                if not result.tool_calls:
                    state["status"] = "completed"

                    break

                # 10. 执行工具
                for tool_call in result.tool_calls:
                    await self._middleware.before_tool(
                        state,
                        tool_call,
                    )

                    tool_result = await executor.execute(tool_call)

                    # 11. 转换工具结果
                    tool_result = await self._middleware.transform_tool_result(
                        state,
                        tool_call,
                        tool_result,
                    )

                    # 12. 更新消息历史
                    state["messages"].append(tool_result)

                    await self._middleware.after_tool(
                        state,
                        tool_call,
                        tool_result,
                    )

        except Exception as exc:
            state["status"] = "failed"

            state["error"] = str(exc)

        finally:
            # 13. Agent 执行结束
            try:
                await self._middleware.after_agent(state)

            except Exception as exc:
                logger.error(
                    "Agent 结束钩子执行失败：%s",
                    type(exc).__name__,
                )

                if state["status"] != "failed":
                    state["status"] = "failed"
                    state["error"] = str(exc)

        return state
