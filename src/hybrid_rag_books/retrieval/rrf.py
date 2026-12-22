"""Reciprocal Rank Fusion (Cormack et al., 2009) for merging ranked hit lists."""

from __future__ import annotations

from collections.abc import Sequence

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing.base import SearchHit

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[SearchHit]],
    *,
    top_k: int,
    k: int = DEFAULT_RRF_K,
) -> list[SearchHit]:
    """Merge ranked SearchHit lists via sum(1 / (k + rank)) with deterministic tie-breaking."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for hits in rankings:
        seen_in_list: set[str] = set()
        for hit in hits:
            chunk_id = hit.chunk.chunk_id
            if chunk_id in seen_in_list:
                continue
            if hit.rank <= 0:
                raise ValueError(
                    f"hit.rank must be positive, got {hit.rank} for chunk {chunk_id!r}"
                )
            seen_in_list.add(chunk_id)
            chunks.setdefault(chunk_id, hit.chunk)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + hit.rank)

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    return [
        SearchHit(chunk=chunks[chunk_id], score=score, rank=rank)
        for rank, (chunk_id, score) in enumerate(ordered, start=1)
    ]
