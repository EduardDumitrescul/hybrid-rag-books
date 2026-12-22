"""Source-agnostic contracts for splitting books into indexed passages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from hybrid_rag_books.reading.base import BookDocument


@dataclass(frozen=True)
class Chunk:
    """A single passage extracted from a book chapter with provenance."""

    chunk_id: str
    book_id: str
    chapter: str
    text: str
    start_char: int
    end_char: int


class Chunker(Protocol):
    """Contract for pluggable document chunking strategies."""

    def chunk(self, doc: BookDocument) -> list[Chunk]: ...
