"""Zero-shot LLM baseline answering without access to the book corpus."""

from __future__ import annotations

import math
from collections.abc import Sequence

from hybrid_rag_books.generation.base import GenerationRequest, LLMClient
from hybrid_rag_books.generation.prompts import (
    build_chapter_paragraph_messages,
    build_zero_shot_qa_messages,
)
from hybrid_rag_books.systems.base import AnswerResult, ChapterResult


class ZeroShotLLMSystem:
    """Runs an open-weight LLM directly with no retrieved passages."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        max_new_tokens_qa: int = 256,
        max_new_tokens_chapter: int = 512,
        temperature_qa: float = 0.0,
        temperature_chapter: float = 0.7,
    ) -> None:
        if max_new_tokens_qa <= 0 or max_new_tokens_chapter <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if (
            not math.isfinite(temperature_qa)
            or temperature_qa < 0.0
            or not math.isfinite(temperature_chapter)
            or temperature_chapter < 0.0
        ):
            raise ValueError("temperature must be finite and non-negative.")
        self._llm = llm
        self._max_new_tokens_qa = max_new_tokens_qa
        self._max_new_tokens_chapter = max_new_tokens_chapter
        self._temperature_qa = temperature_qa
        self._temperature_chapter = temperature_chapter

    def answer_question(self, question: str) -> AnswerResult:
        """Answer a question solely from the model's parametric memory."""
        request = GenerationRequest(
            messages=build_zero_shot_qa_messages(question),
            max_new_tokens=self._max_new_tokens_qa,
            temperature=self._temperature_qa,
        )
        answer = self._llm.generate(request).strip()
        return AnswerResult(
            system="llm",
            question=question,
            answer=answer,
            citations=(),
            abstained=False,
        )

    def write_chapter(
        self,
        title: str,
        outline: Sequence[str],
        *,
        book_titles: Sequence[str] = (),
    ) -> ChapterResult:
        """Generate a chapter paragraph by paragraph without retrieved context."""
        if not title.strip():
            raise ValueError("title must be non-empty.")
        paragraphs: list[str] = []
        previous = ""
        for line in outline:
            if not line.strip():
                raise ValueError("outline line must be non-empty.")
            request = GenerationRequest(
                messages=build_chapter_paragraph_messages(
                    chapter_title=title,
                    outline_line=line,
                    previous_paragraph=previous,
                    book_titles=book_titles,
                ),
                max_new_tokens=self._max_new_tokens_chapter,
                temperature=self._temperature_chapter,
            )
            paragraph = self._llm.generate(request).strip()
            paragraphs.append(paragraph)
            previous = paragraph
        return ChapterResult(
            system="llm",
            title=title,
            paragraphs=tuple(paragraphs),
            citations_per_paragraph=tuple(() for _ in paragraphs),
        )
