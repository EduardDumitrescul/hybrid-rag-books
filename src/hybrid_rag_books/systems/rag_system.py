"""Retrieval-augmented generation system combining Retriever and LLMClient."""

from __future__ import annotations

import math
from collections.abc import Sequence

from hybrid_rag_books.generation.base import GenerationRequest, LLMClient
from hybrid_rag_books.generation.prompts import (
    ABSTENTION_TEXT,
    build_chapter_paragraph_messages,
    build_rag_qa_messages,
)
from hybrid_rag_books.indexing.base import SearchHit
from hybrid_rag_books.retrieval.base import Retriever
from hybrid_rag_books.systems.base import AnswerResult, ChapterResult


class RAGSystem:
    """Answers questions and writes chapters grounded in retrieved book passages."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        *,
        top_k_qa: int = 3,
        top_k_chapter: int = 3,
        max_new_tokens_qa: int = 256,
        max_new_tokens_chapter: int = 512,
        temperature_qa: float = 0.0,
        temperature_chapter: float = 0.7,
    ) -> None:
        if top_k_qa <= 0 or top_k_chapter <= 0:
            raise ValueError("top_k_qa and top_k_chapter must be positive.")
        if max_new_tokens_qa <= 0 or max_new_tokens_chapter <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if (
            not math.isfinite(temperature_qa)
            or temperature_qa < 0.0
            or not math.isfinite(temperature_chapter)
            or temperature_chapter < 0.0
        ):
            raise ValueError("temperature must be finite and non-negative.")
        self._retriever = retriever
        self._llm = llm
        self._top_k_qa = top_k_qa
        self._top_k_chapter = top_k_chapter
        self._max_new_tokens_qa = max_new_tokens_qa
        self._max_new_tokens_chapter = max_new_tokens_chapter
        self._temperature_qa = temperature_qa
        self._temperature_chapter = temperature_chapter

    def answer_question(self, question: str) -> AnswerResult:
        """Retrieve passages, abstain if below threshold, otherwise generate cited answer."""
        if not question.strip():
            raise ValueError("question must be non-empty.")
        retrieval = self._retriever.retrieve(question, top_k=self._top_k_qa)
        if retrieval.abstained:
            return AnswerResult(
                system="rag",
                question=question,
                answer=ABSTENTION_TEXT,
                citations=(),
                abstained=True,
                top_score=retrieval.top_score,
            )

        request = GenerationRequest(
            messages=build_rag_qa_messages(question, retrieval.hits),
            max_new_tokens=self._max_new_tokens_qa,
            temperature=self._temperature_qa,
        )
        answer = self._llm.generate(request).strip()
        abstained = answer == ABSTENTION_TEXT
        return AnswerResult(
            system="rag",
            question=question,
            answer=answer,
            citations=() if abstained else retrieval.hits,
            abstained=abstained,
            top_score=retrieval.top_score,
        )

    def write_chapter(
        self,
        title: str,
        outline: Sequence[str],
        *,
        book_titles: Sequence[str] = (),
    ) -> ChapterResult:
        """Generate a chapter grounded in retrieved passages with paragraph continuity."""
        if not title.strip():
            raise ValueError("title must be non-empty.")
        paragraphs: list[str] = []
        citations: list[tuple[SearchHit, ...]] = []
        previous = ""
        for line in outline:
            if not line.strip():
                raise ValueError("outline line must be non-empty.")
            retrieval = self._retriever.retrieve(line, top_k=self._top_k_chapter)
            hits = () if retrieval.abstained else retrieval.hits
            request = GenerationRequest(
                messages=build_chapter_paragraph_messages(
                    chapter_title=title,
                    outline_line=line,
                    previous_paragraph=previous,
                    hits=hits,
                    book_titles=book_titles,
                ),
                max_new_tokens=self._max_new_tokens_chapter,
                temperature=self._temperature_chapter,
            )
            paragraph = self._llm.generate(request).strip()
            paragraphs.append(paragraph)
            citations.append(hits)
            previous = paragraph
        return ChapterResult(
            system="rag",
            title=title,
            paragraphs=tuple(paragraphs),
            citations_per_paragraph=tuple(citations),
        )
