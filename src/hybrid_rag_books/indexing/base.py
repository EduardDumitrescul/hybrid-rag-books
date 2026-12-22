"""Source-agnostic contracts for embedders, search hits, and persisted indexes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from hybrid_rag_books.chunking.base import Chunk


class Embedder(Protocol):
    """Contract for pluggable dense text embedding models."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a 2D float array of shape (len(texts), dim)."""
        ...


@dataclass(frozen=True)
class SearchHit:
    """A ranked chunk returned by a sparse or dense index."""

    chunk: Chunk
    score: float
    rank: int


class SparseIndex(Protocol):
    """Contract for pluggable lexical/sparse retrieval indexes."""

    def search(self, query: str, top_k: int) -> list[SearchHit]: ...

    def save(self, index_dir: Path) -> None: ...
