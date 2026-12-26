"""Pure information retrieval system returning verbatim passages without an LLM."""

from __future__ import annotations

from collections.abc import Sequence

from hybrid_rag_books.indexing.base import SearchHit
from hybrid_rag_books.retrieval.base import Retriever
from hybrid_rag_books.systems.base import AnswerResult, ChapterResult

NOT_FOUND_TEXT = "not found"


class IRSystem:
    """Returns verbatim retrieved passages and abstains below the relevance threshold."""

    def __init__(self, retriever: Retriever, top_k: int = 3) -> None:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        self._retriever = retriever
        self._top_k = top_k

    def answer_question(self, question: str) -> AnswerResult:
        """Retrieve top_k verbatim passages or return 'not found' when abstaining."""
        if not question.strip():
            raise ValueError("question must be non-empty.")
        result = self._retriever.retrieve(question, top_k=self._top_k)
        if result.abstained:
            return AnswerResult(
                system="ir",
                question=question,
                answer=NOT_FOUND_TEXT,
                citations=(),
                abstained=True,
            )
        answer = "\n\n".join(hit.chunk.text.strip() for hit in result.hits)
        return AnswerResult(
            system="ir",
            question=question,
            answer=answer,
            citations=result.hits,
            abstained=False,
        )

    def write_chapter(self, title: str, outline: Sequence[str]) -> ChapterResult:
        """Retrieve verbatim passages for each outline line in sequence."""
        if not title.strip():
            raise ValueError("title must be non-empty.")
        paragraphs: list[str] = []
        citations: list[tuple[SearchHit, ...]] = []
        for line in outline:
            if not line.strip():
                raise ValueError("outline line must be non-empty.")
            result = self._retriever.retrieve(line, top_k=1)
            if result.abstained:
                paragraphs.append(NOT_FOUND_TEXT)
                citations.append(())
            else:
                paragraphs.append(result.hits[0].chunk.text.strip())
                citations.append(result.hits)
        return ChapterResult(
            system="ir",
            title=title,
            paragraphs=tuple(paragraphs),
            citations_per_paragraph=tuple(citations),
        )
