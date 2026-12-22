import json
from collections.abc import Sequence

import tiktoken
from langchain_core.messages import BaseMessage


class TokenCounter:
    def __init__(
        self,
        encoding_name: str = "cl100k_base",
    ) -> None:

        self._encoding = tiktoken.get_encoding(encoding_name)

    def count_text(
        self,
        text: str,
    ) -> int:

        return len(
            self._encoding.encode(
                text,
                disallowed_special=(),
            )
        )

    def count_messages(
        self,
        messages: Sequence[BaseMessage],
    ) -> int:

        total = 0

        for message in messages:
            data = json.dumps(
                message.model_dump(),
                ensure_ascii=False,
                default=str,
            )

            total += self.count_text(data)

        return total
