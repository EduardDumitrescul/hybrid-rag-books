"""Source-agnostic contracts for reading and structuring raw books."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class BookChapter:
    """A single normalized chapter extracted from a book."""

    title: str
    text: str


@dataclass(frozen=True)
class BookDocument:
    """Normalized book content ready for chunking."""

    book_id: str
    chapters: tuple[BookChapter, ...]


class BookReader(Protocol):
    """Contract for format- or source-specific book readers."""

    def read(self, book_id: str, path: Path) -> BookDocument: ...
