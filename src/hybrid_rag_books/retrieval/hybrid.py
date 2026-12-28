"""Hybrid retrieval pipeline combining sparse search, dense search, RRF, and reranking."""

from __future__ import annotations

import math

from hybrid_rag_books.indexing.base import Embedder, SparseIndex
from hybrid_rag_books.indexing.dense_index import DenseIndex
from hybrid_rag_books.retrieval.base import Reranker, RetrievalResult
from hybrid_rag_books.retrieval.rrf import DEFAULT_RRF_K, reciprocal_rank_fusion


class HybridRetriever:
    """Runs BM25 + dense cosine + RRF + optional reranking + abstention gate."""

    def __init__(
        self,
        *,
        sparse: SparseIndex,
        dense: DenseIndex,
        embedder: Embedder,
        reranker: Reranker | None = None,
        sparse_top_k: int = 30,
        dense_top_k: int = 30,
        rrf_k: int = DEFAULT_RRF_K,
        rerank_top_k: int = 30,
        abstention_threshold: float | None = None,
    ) -> None:
        for name, value in (
            ("sparse_top_k", sparse_top_k),
            ("dense_top_k", dense_top_k),
            ("rrf_k", rrf_k),
            ("rerank_top_k", rerank_top_k),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if abstention_threshold is not None and not math.isfinite(abstention_threshold):
            raise ValueError(f"abstention_threshold must be finite, got {abstention_threshold}")
        self._sparse = sparse
        self._dense = dense
        self._embedder = embedder
        self._reranker = reranker
        self._sparse_top_k = sparse_top_k
        self._dense_top_k = dense_top_k
        self._rrf_k = rrf_k
        self._rerank_top_k = rerank_top_k
        self._abstention_threshold = abstention_threshold

    def with_abstention_threshold(self, threshold: float | None) -> HybridRetriever:
        """Return a new HybridRetriever sharing loaded indexes with a different threshold."""
        return HybridRetriever(
            sparse=self._sparse,
            dense=self._dense,
            embedder=self._embedder,
            reranker=self._reranker,
            sparse_top_k=self._sparse_top_k,
            dense_top_k=self._dense_top_k,
            rrf_k=self._rrf_k,
            rerank_top_k=self._rerank_top_k,
            abstention_threshold=threshold,
        )

    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult:
        """Retrieve up to top_k passages or abstain when relevance falls below threshold."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not query.strip():
            return RetrievalResult(hits=(), abstained=True, top_score=None)

        sparse_hits = self._sparse.search(query, self._sparse_top_k)
        dense_hits = self._dense.search(query, self._embedder, self._dense_top_k)
        candidate_k = max(top_k, self._rerank_top_k) if self._reranker else top_k
        fused = reciprocal_rank_fusion([sparse_hits, dense_hits], top_k=candidate_k, k=self._rrf_k)
        if not fused:
            return RetrievalResult(hits=(), abstained=True, top_score=None)

        final_hits = self._reranker.rerank(query, fused, top_k) if self._reranker else fused[:top_k]
        if not final_hits:
            return RetrievalResult(hits=(), abstained=True, top_score=None)

        top_score = final_hits[0].score
        if self._abstention_threshold is not None:
            passing = [h for h in final_hits[:top_k] if h.score >= self._abstention_threshold]
            if not passing:
                return RetrievalResult(hits=(), abstained=True, top_score=top_score)
            return RetrievalResult(hits=tuple(passing), abstained=False, top_score=top_score)
        return RetrievalResult(hits=tuple(final_hits[:top_k]), abstained=False, top_score=top_score)
