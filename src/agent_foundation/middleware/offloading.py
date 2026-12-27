import asyncio
import json

from langchain_core.messages import ToolMessage
from langchain_core.messages.tool import ToolCall

from agent_foundation.core.state import AgentState
from agent_foundation.core.tool_executor import ToolLike
from agent_foundation.infrastructure.context_store import (
    ContextStore,
)
from agent_foundation.infrastructure.token_counter import (
    TokenCounter,
)
from agent_foundation.middleware.base_interface import AgentMiddleware


class OffloadingMiddleware(AgentMiddleware):
    def __init__(
        self,
        max_tool_tokens: int = 4000,
        store: ContextStore | None = None,
    ) -> None:

        if max_tool_tokens <= 0:
            raise ValueError("工具结果预算必须大于 0")

        self._max_tool_tokens = max_tool_tokens

        self._store = store if store is not None else ContextStore()

        self._counter = TokenCounter()

    def get_system_prompt(self) -> str:

        return """
## 上下文卸载规范

当工具结果包含 offloaded=true 时，
表示完整内容已保存到外部存储。

使用 read_context 分段读取。

要求：
1. 根据 file_id 读取相关数据。
2. 根据 next_offset 继续读取。
3. has_more=false 表示读取结束。
4. 不得将 preview 当作完整数据。
5. 不得推测未读取的内容。
"""

    def get_tools(
        self,
        state: AgentState,
    ) -> list[ToolLike]:

        async def read_context(
            file_id: str,
            offset: int = 0,
            limit: int = 2000,
        ) -> str:
            """分段读取当前任务已卸载的工具结果。"""

            offloading_state = state["extensions"].get("offloading")

            if not isinstance(offloading_state, dict):
                raise PermissionError("Offloaded file is not available to this task")

            files = offloading_state.get("files")

            if not isinstance(files, set) or file_id not in files:
                raise PermissionError("当前任务无权访问该文件")

            result = await asyncio.to_thread(
                self._store.read,
                file_id,
                offset,
                limit,
            )

            return json.dumps(
                result,
                ensure_ascii=False,
            )

        return [read_context]

    async def transform_tool_result(
        self,
        state: AgentState,
        tool_call: ToolCall,
        result: ToolMessage,
    ) -> ToolMessage:

        if tool_call["name"] == "read_context" or result.status == "error":
            return result

        content = (
            result.content
            if isinstance(result.content, str)
            else json.dumps(
                result.content,
                ensure_ascii=False,
                default=str,
            )
        )

        tokens = self._counter.count_text(content)

        if tokens <= self._max_tool_tokens:
            return result

        extensions = state.setdefault("extensions", {})
        offloading_state = extensions.setdefault("offloading", {})

        if not isinstance(offloading_state, dict):
            raise RuntimeError("Offloading middleware state is invalid")

        files = offloading_state.setdefault("files", set())

        if not isinstance(files, set):
            raise RuntimeError("Offloading middleware files state is invalid")

        file_id = await asyncio.to_thread(
            self._store.save,
            content,
        )

        files.add(file_id)

        reference = {
            "offloaded": True,
            "file_id": file_id,
            "source_tool": tool_call["name"],
            "estimated_tokens": tokens,
            "total_chars": len(content),
            "preview": content[:300],
            "instruction": ("使用 read_context 分段读取完整内容"),
        }

        return result.model_copy(
            update={
                "content": json.dumps(
                    reference,
                    ensure_ascii=False,
                )
            }
        )
