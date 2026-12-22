"""Deterministic unit tests for Reciprocal Rank Fusion."""

from __future__ import annotations

import pytest

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing.base import SearchHit
from hybrid_rag_books.retrieval import reciprocal_rank_fusion


def _make_hit(chunk_id: str, rank: int, score: float = 1.0) -> SearchHit:
    chunk = Chunk(
        chunk_id=chunk_id,
        book_id="1",
        chapter="CHAPTER I",
        text=f"text for {chunk_id}",
        start_char=0,
        end_char=10,
    )
    return SearchHit(chunk=chunk, score=score, rank=rank)


def test_rrf_boosts_consensus_chunk_above_single_list_top_hit() -> None:
    sparse = [_make_hit("a", rank=1), _make_hit("b", rank=2)]
    dense = [_make_hit("c", rank=1), _make_hit("b", rank=2)]

    fused = reciprocal_rank_fusion([sparse, dense], top_k=3, k=60)

    assert [h.chunk.chunk_id for h in fused] == ["b", "a", "c"]
    assert [h.rank for h in fused] == [1, 2, 3]
    assert fused[0].score == pytest.approx(2.0 / 62)
    assert fused[1].score == pytest.approx(1.0 / 61)


def test_rrf_ignores_duplicate_chunk_within_same_ranking() -> None:
    ranking = [_make_hit("a", rank=1), _make_hit("a", rank=2)]

    fused = reciprocal_rank_fusion([ranking], top_k=2, k=60)

    assert len(fused) == 1
    assert fused[0].score == pytest.approx(1.0 / 61)


def test_rrf_handles_empty_rankings_and_caps_top_k() -> None:
    assert reciprocal_rank_fusion([], top_k=3) == []
    assert reciprocal_rank_fusion([[], []], top_k=3) == []

    sparse = [_make_hit("a", rank=1), _make_hit("b", rank=2), _make_hit("c", rank=3)]
    assert len(reciprocal_rank_fusion([sparse], top_k=2)) == 2


@pytest.mark.parametrize("bad_rank", [0, -1])
def test_rrf_rejects_non_positive_hit_rank(bad_rank: int) -> None:
    with pytest.raises(ValueError, match="hit.rank must be positive"):
        reciprocal_rank_fusion([[_make_hit("a", rank=bad_rank)]], top_k=1)


@pytest.mark.parametrize(
    ("top_k", "k", "expected_error"),
    [
        (0, 60, "top_k must be positive"),
        (-1, 60, "top_k must be positive"),
        (3, 0, "k must be positive"),
        (3, -5, "k must be positive"),
    ],
)
def test_rrf_rejects_non_positive_parameters(top_k: int, k: int, expected_error: str) -> None:
    with pytest.raises(ValueError, match=expected_error):
        reciprocal_rank_fusion([], top_k=top_k, k=k)
