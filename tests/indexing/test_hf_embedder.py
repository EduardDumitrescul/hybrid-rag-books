"""Unit tests for HuggingFaceEmbedder validation (no torch/GPU required)."""

from __future__ import annotations

import pytest

from hybrid_rag_books.indexing import HuggingFaceEmbedder


@pytest.mark.parametrize(
    ("kwargs", "expected_error"),
    [
        ({"model_id": "   "}, "model_id must be non-empty"),
        ({"batch_size": 0}, "batch_size must be positive"),
        ({"batch_size": -1}, "batch_size must be positive"),
        ({"max_length": 0}, "max_length must be positive"),
        ({"max_length": -1}, "max_length must be positive"),
        ({"tokenizer": object()}, "Pass both tokenizer and model together"),
        ({"model": object()}, "Pass both tokenizer and model together"),
    ],
)
def test_hf_embedder_rejects_invalid_init_params(
    kwargs: dict[str, object],
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        HuggingFaceEmbedder(**kwargs)  # type: ignore[arg-type]


def test_hf_embedder_rejects_empty_texts() -> None:
    embedder = HuggingFaceEmbedder()

    with pytest.raises(ValueError, match="texts must be non-empty"):
        embedder.embed([])
