"""Unit tests for HuggingFaceReranker validation, formatting, and ranking (no GPU required)."""

from __future__ import annotations

import pytest

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing.base import SearchHit
from hybrid_rag_books.retrieval import HuggingFaceReranker
from hybrid_rag_books.retrieval.hf_reranker import _format_body, _rank_hits


class _FakeTokenizer:
    def __init__(
        self,
        *,
        padding_side: str = "left",
        yes_id: int | None = 1,
        no_id: int | None = 2,
        unk_token_id: int | None = 0,
    ) -> None:
        self.padding_side = padding_side
        self.unk_token_id = unk_token_id
        self._tokens = {"yes": yes_id, "no": no_id}

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._tokens.get(token)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10] * max(1, len(text.split()))


def _make_hit(chunk_id: str, score: float, rank: int) -> SearchHit:
    chunk = Chunk(
        chunk_id=chunk_id,
        book_id="1",
        chapter="Chapter 1",
        text="Sample passage text.",
        start_char=0,
        end_char=20,
    )
    return SearchHit(chunk=chunk, score=score, rank=rank)


@pytest.mark.parametrize(
    ("kwargs", "expected_error"),
    [
        ({"model_id": "   "}, "model_id must be non-empty"),
        ({"instruction": "   "}, "instruction must be non-empty"),
        ({"batch_size": 0}, "batch_size must be positive"),
        ({"batch_size": -1}, "batch_size must be positive"),
        ({"max_length": 0}, "max_length must be positive"),
        ({"max_length": -1}, "max_length must be positive"),
        ({"tokenizer": _FakeTokenizer()}, "Pass both tokenizer and model together"),
        ({"model": object()}, "Pass both tokenizer and model together"),
        (
            {"tokenizer": _FakeTokenizer(padding_side="right"), "model": object()},
            "padding_side='left'",
        ),
    ],
)
def test_hf_reranker_rejects_invalid_init_params(
    kwargs: dict[str, object],
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        HuggingFaceReranker(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("top_k", [0, -2])
def test_hf_reranker_rejects_non_positive_top_k(top_k: int) -> None:
    reranker = HuggingFaceReranker()

    with pytest.raises(ValueError, match="top_k must be positive"):
        reranker.rerank("query", [], top_k)


def test_hf_reranker_returns_empty_list_for_empty_hits() -> None:
    reranker = HuggingFaceReranker()

    assert reranker.rerank("query", [], top_k=3) == []


@pytest.mark.parametrize(
    ("yes_id", "no_id", "expected_error"),
    [
        (None, 2, "missing 'yes'/'no' tokens"),
        (0, 2, "unk_token_id"),
        (3, 3, "same ID"),
    ],
)
def test_cache_template_and_label_ids_rejects_bad_vocab(
    yes_id: int | None,
    no_id: int | None,
    expected_error: str,
) -> None:
    reranker = HuggingFaceReranker(
        tokenizer=_FakeTokenizer(yes_id=yes_id, no_id=no_id),
        model=object(),
    )

    with pytest.raises(ValueError, match=expected_error):
        reranker._cache_template_and_label_ids()


def test_format_body_includes_instruction_query_and_document() -> None:
    body = _format_body("Find answers.", "Who built it?", "Victor built it.")

    assert "<Instruct>: Find answers." in body
    assert "<Query>: Who built it?" in body
    assert "<Document>: Victor built it." in body


def test_rank_hits_sorts_descending_assigns_ranks_and_slices_top_k() -> None:
    hits = [_make_hit("1:1:0", 10.0, 1), _make_hit("1:1:1", 9.0, 2), _make_hit("1:1:2", 8.0, 3)]

    ranked = _rank_hits(hits, [0.2, 0.9, 0.5], top_k=2)

    assert [(h.chunk.chunk_id, h.score, h.rank) for h in ranked] == [
        ("1:1:1", 0.9, 1),
        ("1:1:2", 0.5, 2),
    ]
