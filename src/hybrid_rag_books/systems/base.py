"""Source-agnostic contracts and result types for QA and chapter systems."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from hybrid_rag_books.indexing.base import SearchHit


@dataclass(frozen=True)
class AnswerResult:
    """Output of answering one Task 1 question."""

    system: str
    question: str
    answer: str
    citations: tuple[SearchHit, ...]
    abstained: bool
    top_score: float | None = None


@dataclass(frozen=True)
class ChapterResult:
    """Output of generating one Task 2 chapter paragraph by paragraph."""

    system: str
    title: str
    paragraphs: tuple[str, ...]
    citations_per_paragraph: tuple[tuple[SearchHit, ...], ...]


class BenchmarkSystem(Protocol):
    """Unified interface implemented by IR, Zero-Shot LLM, and RAG systems."""

    def answer_question(self, question: str) -> AnswerResult: ...

    def write_chapter(self, title: str, outline: Sequence[str]) -> ChapterResult: ...
