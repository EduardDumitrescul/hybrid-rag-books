"""Balanced dual-book retrieval wrapper for Task 2 cross-book chapter generation."""

from __future__ import annotations

import math
from collections.abc import Sequence

from hybrid_rag_books.indexing.base import SearchHit
from hybrid_rag_books.retrieval.base import RetrievalResult, Retriever

DEFAULT_CANDIDATE_K = 30


def _validate_book_ids(book_ids: tuple[str, str]) -> tuple[str, str]:
    """Ensure book_ids are two distinct non-empty IDs after stripping whitespace."""
    first_id, second_id = book_ids[0].strip(), book_ids[1].strip()
    if not first_id or not second_id or first_id == second_id:
        raise ValueError(f"book_ids must be two distinct non-empty IDs, got {book_ids!r}")
    return first_id, second_id


def balance_dual_book_hits(
    hits: Sequence[SearchHit],
    book_ids: tuple[str, str],
    top_k: int,
) -> list[SearchHit]:
    """Filter hits to two target books and interleave them ~50/50 up to top_k.

    Preserves each book's relative ranking while ensuring neither book crowds out the
    other when one book dominates the similarity scores. Falls back to the remaining
    book if one side has fewer hits than its share.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    first_id, second_id = _validate_book_ids(book_ids)

    first_hits = [h for h in hits if str(h.chunk.book_id) == first_id]
    second_hits = [h for h in hits if str(h.chunk.book_id) == second_id]

    selected: list[SearchHit] = []
    idx = 0
    while len(selected) < top_k and (idx < len(first_hits) or idx < len(second_hits)):
        if idx < len(first_hits):
            selected.append(first_hits[idx])
        if len(selected) < top_k and idx < len(second_hits):
            selected.append(second_hits[idx])
        idx += 1

    return [
        SearchHit(chunk=hit.chunk, score=hit.score, rank=rank)
        for rank, hit in enumerate(selected, start=1)
    ]


class DualBookRetriever:
    """Wraps any Retriever to return ~50/50 balanced passages from two target books."""

    def __init__(
        self,
        base: Retriever,
        book_ids: tuple[str, str],
        *,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        abstention_threshold: float | None = None,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError(f"candidate_k must be positive, got {candidate_k}")
        if abstention_threshold is not None and not math.isfinite(abstention_threshold):
            raise ValueError(f"abstention_threshold must be finite, got {abstention_threshold}")
        self._base = base
        self._book_ids = _validate_book_ids(book_ids)
        self._candidate_k = candidate_k
        self._abstention_threshold = abstention_threshold

    def retrieve(self, query: str, top_k: int = 4) -> RetrievalResult:
        """Retrieve a wide pool from base and interleave results from both target books."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        pool = self._base.retrieve(query, top_k=max(self._candidate_k, top_k))
        if pool.abstained:
            return RetrievalResult(hits=(), abstained=True, top_score=pool.top_score)
        balanced = balance_dual_book_hits(pool.hits, self._book_ids, top_k)
        if self._abstention_threshold is not None:
            balanced = [h for h in balanced if h.score >= self._abstention_threshold]
        top_score = max(h.score for h in balanced) if balanced else None
        return RetrievalResult(
            hits=tuple(balanced),
            abstained=not balanced,
            top_score=top_score,
        )
