"""Prompt builders for zero-shot QA, grounded RAG QA, and chapter generation."""

from __future__ import annotations

from collections.abc import Sequence

from hybrid_rag_books.generation.base import ChatMessage
from hybrid_rag_books.indexing.base import SearchHit

ABSTENTION_TEXT = "The provided books do not contain the answer."

_ZERO_SHOT_QA_SYSTEM = (
    "You are a concise literary assistant. Answer the question from memory. "
    "If you are unsure, say so clearly."
)
_RAG_QA_SYSTEM = (
    "You are a strict grounded QA assistant. Answer ONLY using the provided book passages. "
    "Cite each supporting passage as [book_id | chapter | chunk_id]. "
    f"If the passages do not contain the answer, reply exactly: {ABSTENTION_TEXT}"
)
_CHAPTER_SYSTEM = (
    "You write fluent, cohesive literary prose matching the requested outline line. "
    "Stay faithful to known facts from the books and keep continuity with prior text."
)


def build_zero_shot_qa_messages(question: str) -> tuple[ChatMessage, ...]:
    """Build chat messages for a zero-shot QA query without book passages."""
    _require_non_empty(question, "question")
    return (
        ChatMessage(role="system", content=_ZERO_SHOT_QA_SYSTEM),
        ChatMessage(role="user", content=question.strip()),
    )


def build_rag_qa_messages(
    question: str,
    hits: Sequence[SearchHit],
) -> tuple[ChatMessage, ...]:
    """Build grounded QA messages embedding formatted passages with citation IDs."""
    _require_non_empty(question, "question")
    if not hits:
        raise ValueError("hits must be non-empty for grounded RAG prompts.")

    passages = _format_passages(hits)
    user_content = f"Passages:\n{passages}\n\nQuestion: {question.strip()}"
    return (
        ChatMessage(role="system", content=_RAG_QA_SYSTEM),
        ChatMessage(role="user", content=user_content),
    )


def build_chapter_paragraph_messages(
    *,
    chapter_title: str,
    outline_line: str,
    previous_paragraph: str = "",
    hits: Sequence[SearchHit] = (),
) -> tuple[ChatMessage, ...]:
    """Build messages to generate one chapter paragraph with optional grounding."""
    _require_non_empty(chapter_title, "chapter_title")
    _require_non_empty(outline_line, "outline_line")

    parts = [f"Chapter title: {chapter_title.strip()}"]
    if previous_paragraph.strip():
        parts.append(f"Previous paragraph:\n{previous_paragraph.strip()}")
    if hits:
        parts.append(f"Reference passages:\n{_format_passages(hits)}")
    parts.append(f"Write the next paragraph following this outline line:\n{outline_line.strip()}")
    return (
        ChatMessage(role="system", content=_CHAPTER_SYSTEM),
        ChatMessage(role="user", content="\n\n".join(parts)),
    )


def _format_passages(hits: Sequence[SearchHit]) -> str:
    blocks = [
        f"[{h.chunk.book_id} | {h.chunk.chapter} | {h.chunk.chunk_id}]\n{h.chunk.text.strip()}"
        for h in hits
    ]
    return "\n\n".join(blocks)


def _require_non_empty(value: str, name: str) -> None:
    if not value.strip():
        raise ValueError(f"{name} must be non-empty.")
