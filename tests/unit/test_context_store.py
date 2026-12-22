from pathlib import Path

import pytest

from agent_foundation.infrastructure.context_store import (
    ContextStore,
)


def test_context_store(
    tmp_path: Path,
) -> None:

    store = ContextStore(tmp_path)

    file_id = store.save("abcdefghij")

    first = store.read(
        file_id,
        offset=0,
        limit=5,
    )

    assert first["content"] == "abcde"
    assert first["has_more"] is True

    second = store.read(
        file_id,
        offset=first["next_offset"],
        limit=5,
    )

    assert second["content"] == "fghij"
    assert second["has_more"] is False


def test_invalid_file_id(
    tmp_path: Path,
) -> None:

    store = ContextStore(tmp_path)

    with pytest.raises(ValueError):
        store.read("../secret")
