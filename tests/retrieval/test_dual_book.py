"""Unit tests for balanced dual-book retrieval helper and wrapper."""

from __future__ import annotations

import pytest

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing.base import SearchHit
from hybrid_rag_books.retrieval import DualBookRetriever, RetrievalResult, balance_dual_book_hits


def _hit(book_id: str, idx: int, score: float) -> SearchHit:
    text = "Passage."
    return SearchHit(
        chunk=Chunk(
            chunk_id=f"{book_id}:1:{idx}",
            book_id=book_id,
            chapter="Chapter 1",
            text=text,
            start_char=0,
            end_char=len(text),
        ),
        score=score,
        rank=idx + 1,
    )


class _FakeRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self._result = result

    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult:
        del query, top_k
        return self._result


def test_balance_dual_book_hits_interleaves_and_ignores_other_books() -> None:
    hits = [
        _hit("999", 0, 0.99),
        _hit("40010", 0, 0.95),
        _hit("40010", 1, 0.90),
        _hit("40010", 2, 0.85),
        _hit("120", 0, 0.70),
        _hit("120", 1, 0.65),
    ]

    balanced = balance_dual_book_hits(hits, ("120", "40010"), top_k=4)

    assert [(h.chunk.book_id, h.rank) for h in balanced] == [
        ("120", 1),
        ("40010", 2),
        ("120", 3),
        ("40010", 4),
    ]


def test_balance_dual_book_hits_backfills_when_one_book_runs_out() -> None:
    hits = [_hit("120", 0, 0.8), _hit("40010", 0, 0.7), _hit("40010", 1, 0.6)]

    balanced = balance_dual_book_hits(hits, ("120", "40010"), top_k=3)

    assert [h.chunk.book_id for h in balanced] == ["120", "40010", "40010"]


@pytest.mark.parametrize(
    ("book_ids", "top_k", "expected_error"),
    [
        (("120", "120"), 4, "two distinct non-empty IDs"),
        (("", "40010"), 4, "two distinct non-empty IDs"),
        (("120", "40010"), 0, "top_k must be positive"),
    ],
)
def test_balance_dual_book_hits_rejects_invalid_args(
    book_ids: tuple[str, str],
    top_k: int,
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        balance_dual_book_hits([], book_ids, top_k=top_k)


def test_dual_book_retriever_abstains_when_no_target_book_matches() -> None:
    base = _FakeRetriever(
        RetrievalResult(hits=(_hit("999", 0, 0.9),), abstained=False, top_score=0.9)
    )
    retriever = DualBookRetriever(base, ("120", "40010"))

    result = retriever.retrieve("voyage", top_k=4)

    assert result.abstained is True
    assert result.hits == ()
    assert result.top_score is None


def test_dual_book_retriever_returns_empty_hits_when_base_abstains() -> None:
    base = _FakeRetriever(
        RetrievalResult(hits=(_hit("120", 0, 0.2),), abstained=True, top_score=0.2)
    )
    retriever = DualBookRetriever(base, ("120", "40010"))

    result = retriever.retrieve("voyage", top_k=4)

    assert result.abstained is True
    assert result.hits == ()
    assert result.top_score == 0.2


def test_dual_book_retriever_filters_target_hits_by_threshold() -> None:
    base = _FakeRetriever(
        RetrievalResult(
            hits=(_hit("999", 0, 0.95), _hit("120", 0, 0.2), _hit("40010", 0, 0.1)),
            abstained=False,
            top_score=0.95,
        )
    )
    retriever = DualBookRetriever(base, ("120", "40010"), abstention_threshold=0.54)

    result = retriever.retrieve("voyage", top_k=4)

    assert result.abstained is True
    assert result.hits == ()
    assert result.top_score is None


def test_dual_book_retriever_rejects_non_finite_threshold() -> None:
    base = _FakeRetriever(RetrievalResult(hits=(), abstained=True, top_score=None))

    with pytest.raises(ValueError, match="abstention_threshold must be finite"):
        DualBookRetriever(base, ("120", "40010"), abstention_threshold=float("nan"))
