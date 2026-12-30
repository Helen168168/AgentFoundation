import asyncio
import json
import logging
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from langchain_core.messages import ToolMessage
from langchain_core.messages.tool import ToolCall

from agent_foundation.core.state import AgentState
from agent_foundation.core.tool_executor import ToolLike
from agent_foundation.middleware.base_interface import AgentMiddleware
from agent_foundation.models.token_counter import Tokenizer, _input_counter

logger = logging.getLogger("agent_foundation")

OFFLOADING_KEY = "offloading"
FILE_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


class ContextPage(TypedDict):
    file_id: str
    content: str
    offset: int
    next_offset: int
    total_chars: int
    has_more: bool


class FileCleanupFailure(TypedDict):
    file_id: str
    error: str


class _ContextFileStore:
    """上下文文件存储。

    负责文件创建、读取、删除及批量回收。
    """

    def __init__(
        self,
        root: str | Path = ".agent_context",
    ) -> None:
        self._root = Path(root).resolve()

        self._root.mkdir(
            parents=True,
            exist_ok=True,
        )

    @staticmethod
    def _validate_file_id(file_id: str) -> None:
        if not FILE_ID_PATTERN.fullmatch(file_id):
            raise ValueError("无效的文件 ID")

    def _get_path(self, file_id: str) -> Path:
        self._validate_file_id(file_id)

        return self._root / f"{file_id}.txt"

    def save(
        self,
        content: str,
    ) -> str:
        """原子写入文件，成功后返回文件 ID。"""

        file_id = uuid4().hex
        path = self._get_path(file_id)

        temp_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._root,
                prefix=f".{file_id}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temp_path = Path(file.name)
                file.write(content)

                file.flush()
                os.fsync(file.fileno())

            os.replace(temp_path, path)

            return file_id

        except BaseException:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

            raise

    def read(
        self,
        file_id: str,
        offset: int = 0,
        limit: int = 2000,
    ) -> ContextPage:
        """按照字符偏移量分段读取文件。"""

        if offset < 0 or not 1 <= limit <= 2000:
            raise ValueError("无效的读取范围")

        path = self._get_path(file_id)

        content = path.read_text(
            encoding="utf-8",
        )

        if offset > len(content):
            raise ValueError("起始位置超出文件长度")

        end = min(
            offset + limit,
            len(content),
        )

        return {
            "file_id": file_id,
            "content": content[offset:end],
            "offset": offset,
            "next_offset": end,
            "total_chars": len(content),
            "has_more": end < len(content),
        }

    def delete(
        self,
        file_id: str,
    ) -> None:
        """删除指定文件，不存在时视为成功。"""

        path = self._get_path(file_id)

        path.unlink(missing_ok=True)

    def delete_many(
        self,
        file_ids: Sequence[str],
    ) -> list[FileCleanupFailure]:
        """批量删除文件，单个文件失败不影响其他文件。"""

        failures: list[FileCleanupFailure] = []

        for file_id in file_ids:
            try:
                self.delete(file_id)

            except Exception as exc:
                failures.append(
                    {
                        "file_id": file_id,
                        "error": str(exc),
                    }
                )

                logger.exception(
                    "Context 文件删除失败：%s",
                    file_id,
                )

        return failures


class StorageMiddleware(AgentMiddleware):
    """Agent 上下文卸载中间件。"""

    def __init__(
        self,
        max_tool_tokens: int = 4000,
        storage_root: str | Path = ".agent_context",
        *,
        tokenizer: Tokenizer | None = None,
    ) -> None:

        if max_tool_tokens <= 0:
            raise ValueError("工具结果预算必须大于 0")

        self._max_tool_tokens = max_tool_tokens

        self._store = _ContextFileStore(
            root=storage_root,
        )

        self._counter = _input_counter(tokenizer)

    @staticmethod
    def _get_offloading_state(
        state: AgentState,
    ) -> dict[str, object]:
        """获取当前 Agent 执行的卸载状态。"""

        extensions = state.get("extensions")

        if not isinstance(extensions, dict):
            raise RuntimeError("Agent extensions 未初始化")

        offloading_state = extensions.get(OFFLOADING_KEY)

        if not isinstance(offloading_state, dict):
            raise RuntimeError("Offloading 状态未初始化")

        return offloading_state

    async def before_agent(
        self,
        state: AgentState,
    ) -> None:
        """初始化本次执行独立的文件记录。"""

        extensions = state.setdefault(
            "extensions",
            {},
        )

        extensions[OFFLOADING_KEY] = {
            "files": [],
        }

    def get_system_prompt(self) -> str:

        return """
## 上下文卸载规范

当工具结果包含 offloaded=true 时，
表示完整内容已经保存到外部文件。

使用 read_context 分段读取。

要求：
1. 根据 file_id 读取相关内容。
2. 使用 next_offset 继续读取。
3. has_more=false 表示读取结束。
4. 不得将 preview 当作完整数据。
5. 不得推测尚未读取的内容。
"""

    def get_tools(
        self,
        state: AgentState,
    ) -> list[ToolLike]:
        """注册上下文读取工具。"""

        async def read_context(
            file_id: str,
            offset: int = 0,
            limit: int = 2000,
        ) -> str:
            """分段读取当前 Agent 已卸载的工具结果。"""

            offloading_state = self._get_offloading_state(state)

            files = offloading_state.get("files")

            if not isinstance(files, list):
                raise RuntimeError("Offloading 文件记录无效")

            if file_id not in files:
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
        """根据 Token 预算决定是否卸载工具结果。"""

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

        file_id = await self.archive(state, content)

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

    async def after_agent(
        self,
        state: AgentState,
    ) -> None:
        """Agent 结束后回收本次执行创建的临时文件。"""

        extensions = state.get("extensions", {})

        if not isinstance(extensions, dict):
            return

        offloading_state = extensions.get(OFFLOADING_KEY)

        if not isinstance(offloading_state, dict):
            return

        files = offloading_state.get("files")

        if not isinstance(files, list) or not files:
            return

        # 先从本次执行状态中取出待清理文件。
        file_ids = list(files)

        # 只删除属于本次执行的文件。
        failures = await asyncio.to_thread(
            self._store.delete_many,
            file_ids,
        )

        failed_ids = {failure["file_id"] for failure in failures}

        # 保留清理失败的记录，便于诊断和后续回收。
        offloading_state["files"] = [file_id for file_id in file_ids if file_id in failed_ids]

        if failures:
            logger.error(
                "Offloading 文件回收失败，失败数量：%d",
                len(failures),
            )

    async def archive(self, state: AgentState, content: str) -> str:
        offloading_state = self._get_offloading_state(state)

        files = offloading_state.get("files")

        if not isinstance(files, list):
            raise RuntimeError("Offloading 文件记录无效")

        file_id = await asyncio.to_thread(
            self._store.save,
            content,
        )

        # 文件创建成功后立即记录。
        files.append(file_id)

        return file_id
