"""BM25Okapi sparse index with JSONL persistence (no pickle)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from rank_bm25 import BM25Okapi

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing.base import SearchHit

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_CHUNKS_FILENAME = "bm25_chunks.jsonl"


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory BM25Okapi index backed by safe JSONL chunk persistence."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build BM25Index from empty chunks.")
        self._chunks = tuple(chunks)
        self._bm25 = BM25Okapi([_tokenize(c.text) for c in self._chunks])

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        """Return up to top_k chunks ranked by BM25 score descending."""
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
        """Persist indexed chunks as JSONL for safe, inspectable reloading."""
        index_dir.mkdir(parents=True, exist_ok=True)
        out_path = index_dir / _CHUNKS_FILENAME
        with out_path.open("w", encoding="utf-8") as handle:
            for chunk in self._chunks:
                handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, index_dir: Path) -> BM25Index:
        """Load chunks from index_dir and rebuild the BM25 index."""
        in_path = index_dir / _CHUNKS_FILENAME
        if not in_path.exists():
            raise FileNotFoundError(f"BM25 index file not found: {in_path}")
        with in_path.open("r", encoding="utf-8") as handle:
            chunks = [Chunk(**json.loads(line)) for line in handle if line.strip()]
        return cls(chunks)
