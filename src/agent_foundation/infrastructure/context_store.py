from pathlib import Path
from typing import TypedDict
from uuid import uuid4


class ContextPage(TypedDict):
    file_id: str
    content: str
    offset: int
    next_offset: int
    total_chars: int
    has_more: bool


class ContextStore:
    def __init__(
        self,
        root: str | Path = ".agent_context",
    ) -> None:

        self._root = Path(root)

        self._root.mkdir(
            parents=True,
            exist_ok=True,
        )

    def save(
        self,
        content: str,
    ) -> str:

        file_id = uuid4().hex

        path = self._root / f"{file_id}.txt"

        path.write_text(
            content,
            encoding="utf-8",
        )

        return file_id

    def read(
        self,
        file_id: str,
        offset: int = 0,
        limit: int = 2000,
    ) -> ContextPage:

        if len(file_id) != 32 or any(char not in "0123456789abcdef" for char in file_id):
            raise ValueError("无效的文件 ID")

        if offset < 0 or not 1 <= limit <= 2000:
            raise ValueError("无效的读取范围")

        path = self._root / f"{file_id}.txt"

        content = path.read_text(encoding="utf-8")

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

        if len(file_id) != 32 or any(char not in "0123456789abcdef" for char in file_id):
            raise ValueError("无效的文件 ID")

        path = self._root / f"{file_id}.txt"

        path.unlink(missing_ok=True)
