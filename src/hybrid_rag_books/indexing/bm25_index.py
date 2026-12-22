"""BM25Okapi sparse index backed by shared JSONL chunk persistence."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from rank_bm25 import BM25Okapi

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing.base import SearchHit
from hybrid_rag_books.indexing.chunk_store import load_chunks, save_chunks

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory BM25Okapi index sharing index_dir/chunks.jsonl with DenseIndex."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build BM25Index from empty chunks.")
        self._chunks = tuple(chunks)
        self._bm25 = BM25Okapi([_tokenize(c.text) for c in self._chunks])

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        """Return up to top_k positive-scoring chunks ranked by BM25 descending."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        tokens = _tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        positive_indices = [i for i, score in enumerate(scores) if float(score) > 0.0]
        positive_indices.sort(key=lambda i: (-float(scores[i]), i))
        return [
            SearchHit(chunk=self._chunks[idx], score=float(scores[idx]), rank=rank)
            for rank, idx in enumerate(positive_indices[:top_k], start=1)
        ]

    def save(self, index_dir: Path) -> None:
        """Persist indexed chunks to the shared chunks.jsonl file."""
        save_chunks(self._chunks, index_dir)

    @classmethod
    def load(cls, index_dir: Path) -> BM25Index:
        """Load shared chunks from index_dir and rebuild the BM25 index."""
        return cls(load_chunks(index_dir))
