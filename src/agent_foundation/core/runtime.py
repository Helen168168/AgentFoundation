import asyncio
import logging
from collections.abc import Mapping, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from agent_foundation.core.exceptions import (
    ContextBudgetError,
    MaxModelCallsExceededError,
)
from agent_foundation.core.state import (
    AgentState,
    ExecutionResult,
    ExecutionStatus,
    create_initial_state,
)
from agent_foundation.core.tool_executor import ToolExecutor, ToolLike
from agent_foundation.middleware.base_interface import AgentMiddleware
from agent_foundation.middleware.manager import MiddlewareManager
from agent_foundation.models.model_adapter import ModelAdapter
from agent_foundation.models.token_counter import (
    InputTokenBudget,
    Tokenizer,
    execution_trace,
)

logger = logging.getLogger("agent_foundation")


class AgentRuntime:
    """Agent 核心运行时，统一调度模型、工具和中间件。"""

    def __init__(
        self,
        model: BaseChatModel,
        tools: Sequence[ToolLike] = (),
        system_prompt: str | ChatPromptTemplate = "",
        max_model_calls: int = 10,
        middlewares: Sequence[AgentMiddleware] = (),
        *,
        fallback_models: Sequence[BaseChatModel] = (),
        fallback_exceptions: tuple[type[Exception], ...] = (TimeoutError, ConnectionError),
        max_input_tokens: int | None = None,
        max_context_tokens: int = 16000,
        max_output_tokens: int = 0,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        if max_model_calls <= 0:
            raise ValueError("最大模型调用次数必须大于 0")

        self._model_adapter = ModelAdapter(
            model, fallback_models=fallback_models, fallback_exceptions=fallback_exceptions
        )
        self.tools = tuple(tools)
        self._system_prompt = system_prompt
        self._max_model_calls = max_model_calls
        self._middlewares = tuple(middlewares)

        # 初始化模型输入预算
        self._input_budget = InputTokenBudget(
            max_context_tokens=max_context_tokens,
            max_output_tokens=max_output_tokens,
            max_input_tokens=max_input_tokens,
            tokenizer=tokenizer,
            profile=self._model_adapter.profile,
            fallback_profiles=self._model_adapter.fallback_profiles,
        )

    def invoke(
        self,
        messages: list[BaseMessage],
        *,
        prompt_variables: Mapping[str, object] | None = None,
    ) -> ExecutionResult:
        """同步执行 Agent。"""

        state = asyncio.run(self.ainvoke(messages, prompt_variables=prompt_variables))

        if state["extensions"].get("max_model_calls_exceeded"):
            return ExecutionResult(
                messages=state["messages"],
                model_calls=state["iteration"],
                status=ExecutionStatus.MAX_MODEL_CALLS_EXCEEDED,
                error=f"Reached maximum model calls ({self._max_model_calls})",
            )

        status = (
            ExecutionStatus.COMPLETED if state["status"] == "completed" else ExecutionStatus.FAILED
        )

        return ExecutionResult(
            messages=state["messages"],
            model_calls=state["iteration"],
            status=status,
            error=state["error"],
        )

    async def abatch(
        self,
        inputs: Sequence[AgentState | list[BaseMessage]],
        *,
        max_concurrency: int | None = None,
        return_exceptions: bool = False,
        prompt_variables: Mapping[str, object] | None = None,
    ) -> list[AgentState | Exception]:
        """按输入顺序返回独立任务的状态，可选收集 ainvoke 抛出的异常。"""
        if max_concurrency is not None and max_concurrency <= 0:
            raise ValueError("max_concurrency 必须大于 0")

        runnable = RunnableLambda[AgentState | list[BaseMessage], AgentState | Exception](
            self.ainvoke
        )
        return await runnable.abatch(
            list(inputs),
            config={"max_concurrency": max_concurrency},
            return_exceptions=return_exceptions,
            prompt_variables=prompt_variables,
        )

    async def ainvoke(
        self,
        state: AgentState | list[BaseMessage],
        *,
        prompt_variables: Mapping[str, object] | None = None,
    ) -> AgentState:
        """异步执行 Agent，统一管理完整执行生命周期。"""

        # 每次执行创建独立状态，保证并发隔离
        messages = state if isinstance(state, list) else state["messages"]
        state = create_initial_state(messages)

        # 每次执行使用独立的中间件管理器
        middleware = MiddlewareManager(self._middlewares)

        # Runtime 内部维护真实模型调用次数
        model_calls = 0

        with execution_trace(state):
            state["status"] = "running"

            try:
                # 1. 收集业务工具及中间件工具
                tools = [
                    *self.tools,
                    *middleware.collect_tools(state),
                ]

                # 2. 初始化工具执行器
                executor = ToolExecutor(tools)
                model_tools = executor.get_tools()
                runnable = None

                # 3. 组装系统提示词
                system_prompt = middleware.build_system_prompt(
                    self._system_prompt, prompt_variables
                )

                # 4. Agent 执行前钩子
                await middleware.before_agent(state)

                # 5. Agent Loop
                while True:
                    # 最大模型调用次数保护
                    if model_calls >= self._max_model_calls:
                        raise MaxModelCallsExceededError("超过最大模型调用次数")

                    # 6. 模型调用前钩子
                    await middleware.before_model(state)

                    # 7. 准备模型输入，检查完整输入预算
                    model_messages = self._input_budget.prepare_input(
                        state,
                        system_prompt,
                        model_tools,
                    )

                    # 8. 更新模型调用次数
                    model_calls += 1
                    state["iteration"] = model_calls

                    # 9. 调用模型
                    if runnable is None:
                        runnable = self._model_adapter.build_runnable(model_tools)
                    result = await self._model_adapter.ainvoke(model_messages, runnable=runnable)

                    state["messages"].append(result)

                    # 10. 模型调用后钩子
                    await middleware.after_model(state, result)

                    # 检查无效工具调用
                    if result.invalid_tool_calls:
                        raise RuntimeError("模型返回了无效的工具调用")

                    # 11. 判断终止条件
                    if not result.tool_calls:
                        state["status"] = "completed"
                        break

                    # 12. 执行工具
                    for tool_call in result.tool_calls:
                        await middleware.before_tool(state, tool_call)

                        tool_result = await executor.execute(tool_call)

                        # 13. 转换工具结果
                        tool_result = await middleware.transform_tool_result(
                            state,
                            tool_call,
                            tool_result,
                        )

                        # 14. 更新消息历史
                        state["messages"].append(tool_result)

                        await middleware.after_tool(
                            state,
                            tool_call,
                            tool_result,
                        )

            except Exception as exc:
                state["status"] = "failed"
                state["error"] = str(exc)

                if isinstance(exc, MaxModelCallsExceededError):
                    state["extensions"]["max_model_calls_exceeded"] = True

                if isinstance(exc, ContextBudgetError):
                    raise

            finally:
                # 15. Agent 执行结束及资源清理
                try:
                    errors = await middleware.after_agent(state)

                    if errors and state["status"] != "failed":
                        state["status"] = "failed"
                        state["error"] = "Agent 中间件清理失败"

                except Exception as exc:
                    logger.error(
                        "Agent 结束钩子执行失败：%s",
                        type(exc).__name__,
                    )

                    if state["status"] != "failed":
                        state["status"] = "failed"
                        state["error"] = str(exc)

        return state
