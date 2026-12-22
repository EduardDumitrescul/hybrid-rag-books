"""Exact cosine dense index backed by L2-normalized NumPy float32 vectors."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing.base import SearchHit

_VECTORS_FILENAME = "dense_vectors.npy"
_CHUNKS_FILENAME = "chunks.jsonl"


class Embedder(Protocol):
    """Contract for pluggable dense text embedding models."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a 2D float array of shape (len(texts), dim)."""
        ...


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D embedding matrix, got shape {matrix.shape}")
    vectors = np.asarray(matrix, dtype=np.float32)
    if not np.all(np.isfinite(vectors)):
        raise ValueError("Embedding matrix contains non-finite values.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any((norms == 0.0) | ~np.isfinite(norms)):
        raise ValueError("Cannot normalize zero-norm or overflowed embedding vector.")
    normalized = vectors / norms
    normalized.setflags(write=False)
    return normalized


class DenseIndex:
    """In-memory exact cosine similarity index (mathematically equivalent to IndexFlatIP)."""

    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            raise ValueError("Cannot build DenseIndex from empty chunks.")
        normalized = _normalize_rows(vectors)
        if normalized.shape[0] != len(chunks):
            raise ValueError(
                f"Vector count ({normalized.shape[0]}) does not match chunks ({len(chunks)})."
            )
        self._chunks = tuple(chunks)
        self._vectors = normalized

    @classmethod
    def from_chunks(cls, chunks: Sequence[Chunk], embedder: Embedder) -> DenseIndex:
        """Embed all chunks using embedder and construct a normalized DenseIndex."""
        if not chunks:
            raise ValueError("Cannot build DenseIndex from empty chunks.")
        vectors = embedder.embed([c.text for c in chunks])
        return cls(chunks, vectors)

    def search(self, query: str, embedder: Embedder, top_k: int) -> list[SearchHit]:
        """Return up to top_k chunks ranked by exact cosine similarity descending."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not query.strip():
            return []

        query_matrix = _normalize_rows(embedder.embed([query]))
        if query_matrix.shape[0] != 1:
            raise ValueError(
                f"Expected 1 query vector, got {query_matrix.shape[0]}."
            )
        query_vec = query_matrix[0]
        if query_vec.shape[0] != self._vectors.shape[1]:
            raise ValueError(
                f"Query embedding dim ({query_vec.shape[0]}) does not match "
                f"index dim ({self._vectors.shape[1]})."
            )

        scores = self._vectors @ query_vec
        limit = min(top_k, len(self._chunks))
        ranked = sorted(range(len(self._chunks)), key=lambda i: (-float(scores[i]), i))
        return [
            SearchHit(chunk=self._chunks[idx], score=float(scores[idx]), rank=rank)
            for rank, idx in enumerate(ranked[:limit], start=1)
        ]

    def save(self, index_dir: Path) -> None:
        """Persist normalized float32 vectors (.npy) and chunk metadata (JSONL)."""
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / _VECTORS_FILENAME, self._vectors)
        with (index_dir / _CHUNKS_FILENAME).open("w", encoding="utf-8") as handle:
            for chunk in self._chunks:
                handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, index_dir: Path) -> DenseIndex:
        """Load persisted vectors and chunks from index_dir."""
        vec_path = index_dir / _VECTORS_FILENAME
        chunks_path = index_dir / _CHUNKS_FILENAME
        if not vec_path.exists():
            raise FileNotFoundError(f"Dense vectors file not found: {vec_path}")
        if not chunks_path.exists():
            raise FileNotFoundError(f"Dense chunks file not found: {chunks_path}")

        vectors = np.load(vec_path, allow_pickle=False)
        with chunks_path.open("r", encoding="utf-8") as handle:
            chunks = [Chunk(**json.loads(line)) for line in handle if line.strip()]
        return cls(chunks, vectors)
