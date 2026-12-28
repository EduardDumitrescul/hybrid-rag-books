"""Deterministic unit tests for HybridRetriever."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing import BM25Index, DenseIndex
from hybrid_rag_books.indexing.base import SearchHit
from hybrid_rag_books.retrieval import HybridRetriever, RetrievalResult


class _KeywordEmbedder:
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for text in texts:
            low = text.lower()
            rows.append([float("whale" in low) + 0.01, float("sherlock" in low) + 0.01])
        return np.array(rows, dtype=np.float32)


class _ConstantScoreReranker:
    def __init__(self, scores_by_id: dict[str, float]) -> None:
        self._scores = scores_by_id

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        ordered = sorted(
            hits,
            key=lambda h: (-self._scores.get(h.chunk.chunk_id, 0.0), h.chunk.chunk_id),
        )
        return [
            SearchHit(chunk=h.chunk, score=self._scores.get(h.chunk.chunk_id, 0.0), rank=rank)
            for rank, h in enumerate(ordered[:top_k], start=1)
        ]


def _make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        book_id="1",
        chapter="CHAPTER I",
        text=text,
        start_char=0,
        end_char=len(text),
    )


def _build_indexes() -> tuple[BM25Index, DenseIndex, _KeywordEmbedder]:
    chunks = [
        _make_chunk("c1", "white whale ocean"),
        _make_chunk("c2", "sherlock baker street"),
        _make_chunk("c3", "frankenstein ingolstadt monster"),
    ]
    embedder = _KeywordEmbedder()
    return BM25Index(chunks), DenseIndex.from_chunks(chunks, embedder), embedder


def test_retrieve_fuses_sparse_and_dense_without_reranker() -> None:
    sparse, dense, embedder = _build_indexes()
    retriever = HybridRetriever(sparse=sparse, dense=dense, embedder=embedder)

    result = retriever.retrieve("sherlock", top_k=2)

    assert result.abstained is False
    assert result.hits[0].chunk.chunk_id == "c2"
    assert len(result.hits) == 2


def test_retrieve_applies_reranker_and_passes_threshold() -> None:
    sparse, dense, embedder = _build_indexes()
    reranker = _ConstantScoreReranker({"c1": 0.9, "c2": 0.2, "c3": 0.1})
    retriever = HybridRetriever(
        sparse=sparse,
        dense=dense,
        embedder=embedder,
        reranker=reranker,
        abstention_threshold=0.5,
    )

    result = retriever.retrieve("sherlock", top_k=2)

    assert result.abstained is False
    assert result.top_score == pytest.approx(0.9)
    assert [h.chunk.chunk_id for h in result.hits] == ["c1"]


def test_retrieve_abstains_when_top_score_below_threshold() -> None:
    sparse, dense, embedder = _build_indexes()
    reranker = _ConstantScoreReranker({"c1": 0.2, "c2": 0.15, "c3": 0.05})
    retriever = HybridRetriever(
        sparse=sparse,
        dense=dense,
        embedder=embedder,
        reranker=reranker,
        abstention_threshold=0.35,
    )

    result = retriever.retrieve("sherlock", top_k=2)

    assert result.abstained is True
    assert result.hits == ()
    assert result.top_score == pytest.approx(0.2)


def test_retrieve_abstains_on_blank_query() -> None:
    sparse, dense, embedder = _build_indexes()
    retriever = HybridRetriever(sparse=sparse, dense=dense, embedder=embedder)

    result = retriever.retrieve("   ", top_k=3)

    assert result == RetrievalResult(hits=(), abstained=True, top_score=None)


def test_retrieve_passes_at_exact_abstention_threshold() -> None:
    sparse, dense, embedder = _build_indexes()
    reranker = _ConstantScoreReranker({"c1": 0.35, "c2": 0.1, "c3": 0.05})
    retriever = HybridRetriever(
        sparse=sparse,
        dense=dense,
        embedder=embedder,
        reranker=reranker,
        abstention_threshold=0.35,
    )

    result = retriever.retrieve("sherlock", top_k=1)

    assert result.abstained is False
    assert result.top_score == pytest.approx(0.35)


@pytest.mark.parametrize("bad_threshold", [float("nan"), float("inf"), float("-inf")])
def test_retriever_rejects_non_finite_abstention_threshold(bad_threshold: float) -> None:
    sparse, dense, embedder = _build_indexes()

    with pytest.raises(ValueError, match="abstention_threshold must be finite"):
        HybridRetriever(
            sparse=sparse,
            dense=dense,
            embedder=embedder,
            abstention_threshold=bad_threshold,
        )


def test_retriever_rejects_non_positive_params() -> None:
    sparse, dense, embedder = _build_indexes()

    with pytest.raises(ValueError, match="sparse_top_k must be positive"):
        HybridRetriever(sparse=sparse, dense=dense, embedder=embedder, sparse_top_k=0)

    retriever = HybridRetriever(sparse=sparse, dense=dense, embedder=embedder)
    with pytest.raises(ValueError, match="top_k must be positive"):
        retriever.retrieve("whale", top_k=0)


def test_with_abstention_threshold_returns_non_mutating_copy() -> None:
    sparse, dense, embedder = _build_indexes()
    reranker = _ConstantScoreReranker({"c1": 0.25, "c2": 0.2})
    strict = HybridRetriever(
        sparse=sparse,
        dense=dense,
        embedder=embedder,
        reranker=reranker,
        rerank_top_k=12,
        abstention_threshold=0.5,
    )

    relaxed = strict.with_abstention_threshold(None)

    assert strict.retrieve("sherlock", top_k=1).abstained is True
    relaxed_result = relaxed.retrieve("sherlock", top_k=1)
    assert relaxed_result.abstained is False
    assert relaxed_result.top_score == pytest.approx(0.25)
    assert relaxed._rerank_top_k == 12
