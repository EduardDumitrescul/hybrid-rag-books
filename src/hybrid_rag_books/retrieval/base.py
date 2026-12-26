"""Source-agnostic contracts for rerankers and retrieval outcomes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from hybrid_rag_books.indexing.base import SearchHit


class Reranker(Protocol):
    """Contract for pluggable candidate reranking models."""

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]: ...


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of retrieval including abstention state."""

    hits: tuple[SearchHit, ...]
    abstained: bool
    top_score: float | None


class Retriever(Protocol):
    """Contract for pluggable retrieval pipelines."""

    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult: ...
