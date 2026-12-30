import json
import logging
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from typing import Protocol

import tiktoken
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langsmith import trace, tracing_context
from langsmith.utils import tracing_is_enabled

from agent_foundation.core.exceptions import ContextBudgetError
from agent_foundation.core.state import AgentState

logger = logging.getLogger("agent_foundation")


@contextmanager
def execution_trace(state: AgentState) -> Iterator[None]:
    """Keep telemetry failures outside the execution and never replay a call."""
    stack = ExitStack()
    run = None
    try:
        enabled = tracing_is_enabled()
        if enabled:
            # Restore the caller's context even if the SDK fails during upload.
            stack.enter_context(tracing_context(enabled=enabled))
            run = stack.enter_context(trace("AgentRuntime", run_type="chain"))
    except Exception:
        logger.warning("LangSmith trace initialization failed")
        try:
            stack.enter_context(tracing_context(enabled=False))
        except Exception:
            logger.warning("LangSmith tracing could not be disabled")

    try:
        yield
    finally:
        try:
            if run is not None:
                run.end(
                    outputs={"status": state["status"], "model_calls": state["iteration"]},
                    error=None if state["status"] == "completed" else "Agent execution failed",
                )
        except Exception:
            logger.warning("LangSmith trace finalization failed")
        try:
            # Close without sending the original exception or its traceback.
            stack.close()
        except Exception:
            logger.warning("LangSmith trace upload failed")


class Tokenizer(Protocol):
    """Tokenizer 抽象接口。"""

    def encode(self, text: str, /) -> Sequence[int]: ...


class TiktokenTokenizer:
    """基于 tiktoken 的 Tokenizer 实现。"""

    def __init__(self, encoding_name: str) -> None:
        self._encoding = tiktoken.get_encoding(encoding_name)

    def encode(self, text: str) -> list[int]:
        return self._encoding.encode_ordinary(text)


def _message_to_dict(message: BaseMessage) -> dict[str, object]:
    """将 LangChain 消息转换为统一的数据结构。"""

    role = {
        "human": "user",
        "ai": "assistant",
    }.get(message.type, message.type)

    result: dict[str, object] = {
        "role": role,
        "content": message.content,
    }

    if message.name:
        result["name"] = message.name

    if isinstance(message, ToolMessage):
        result["tool_call_id"] = message.tool_call_id

    if isinstance(message, AIMessage):
        tool_calls = message.additional_kwargs.get("tool_calls") or message.tool_calls

        if tool_calls:
            result["tool_calls"] = tool_calls

    return result


class TokenCounter:
    """Estimate input size before model invocation."""

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self._tokenizer = tokenizer

    @staticmethod
    def input_budget(
        *,
        max_context_tokens: int,
        max_output_tokens: int = 0,
        max_input_tokens: int | None = None,
    ) -> int:
        """从上下文窗口预留输出空间，再应用输入上限。"""
        if max_output_tokens < 0:
            raise ValueError("Invalid output reservation")
        budget = max_context_tokens - max_output_tokens
        if max_input_tokens is not None:
            budget = min(budget, max_input_tokens)
        if budget <= 0:
            raise ValueError("Input token budget must be positive")
        return budget

    def check_input(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[BaseTool] = (),
        *,
        budget: int,
    ) -> None:
        """检查完整模型输入是否超过单次请求预算。"""
        tokens = self.estimate_input(messages, tools)
        if tokens > budget:
            raise ContextBudgetError(f"Input {tokens} tokens exceeds budget {budget}")

    def count_text(self, text: str) -> int:
        """计算文本 Token 数量。"""

        if self._tokenizer is None:
            raise RuntimeError("尚未配置 tokenizer")

        return len(self._tokenizer.encode(text))

    def _count_data(self, data: object) -> int:
        """序列化结构化数据并计算 Token。"""

        content = json.dumps(
            data,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )

        return self.count_text(content)

    def estimate_input(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[BaseTool] = (),
    ) -> int:
        """估算模型请求的输入 Token。"""

        return self.count_messages(messages) + self.count_tools(tools)

    def count_messages(self, messages: Sequence[BaseMessage]) -> int:
        message_data = [_message_to_dict(message) for message in messages]

        return self._count_data(message_data) if messages else 0

    def count_tools(self, tools: Sequence[BaseTool]) -> int:
        tool_data = []

        for tool in tools:
            schema = tool.tool_call_schema

            if hasattr(schema, "model_json_schema"):
                parameters = schema.model_json_schema()
            elif isinstance(schema, dict):
                parameters = schema
            else:
                parameters = schema.schema()

            parameters = dict(parameters)

            if parameters.get("title") == tool.name:
                parameters.pop("title")

            if parameters.get("description") == tool.description:
                parameters.pop("description")

            tool_data.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": parameters,
                }
            )

        return self._count_data(tool_data) if tools else 0


def _input_counter(tokenizer: Tokenizer | None) -> TokenCounter:
    return TokenCounter(tokenizer if tokenizer is not None else TiktokenTokenizer("cl100k_base"))


class InputTokenBudget:
    """在每次模型调用前检查完整输入预算。"""

    def __init__(
        self,
        *,
        max_context_tokens: int,
        max_output_tokens: int,
        max_input_tokens: int | None,
        tokenizer: Tokenizer | None,
    ) -> None:
        self._budget = TokenCounter.input_budget(
            max_context_tokens=max_context_tokens,
            max_output_tokens=max_output_tokens,
            max_input_tokens=max_input_tokens,
        )
        self._token_counter = _input_counter(tokenizer)

    def prepare_input(
        self, state: AgentState, prompt: str, tools: Sequence[BaseTool]
    ) -> list[BaseMessage]:
        messages = list(state["messages"])
        if prompt:
            messages.insert(0, SystemMessage(content=prompt))
        self._token_counter.check_input(messages, tools, budget=self._budget)
        return messages
