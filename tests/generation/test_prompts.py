"""Unit tests for zero-shot QA, grounded RAG QA, and chapter prompt builders."""

from __future__ import annotations

import pytest

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.generation import (
    ABSTENTION_TEXT,
    build_chapter_paragraph_messages,
    build_rag_qa_messages,
    build_zero_shot_qa_messages,
)
from hybrid_rag_books.indexing.base import SearchHit


def _make_hit(chunk_id: str, text: str, book_id: str = "84") -> SearchHit:
    chunk = Chunk(
        chunk_id=chunk_id,
        book_id=book_id,
        chapter="CHAPTER I",
        text=text,
        start_char=0,
        end_char=len(text),
    )
    return SearchHit(chunk=chunk, score=0.9, rank=1)


def test_build_zero_shot_qa_messages_strips_question() -> None:
    messages = build_zero_shot_qa_messages("  Who built the creature?  ")

    assert [m.role for m in messages] == ["system", "user"]
    assert messages[1].content == "Who built the creature?"


def test_build_rag_qa_messages_includes_citations_and_abstention_rule() -> None:
    hit = _make_hit("84:0:1", "  Victor assembled the creature in Ingolstadt.\n  ")

    messages = build_rag_qa_messages("Where was the creature made?", [hit])

    assert ABSTENTION_TEXT in messages[0].content
    assert "[84 | CHAPTER I | 84:0:1]\nVictor assembled the creature in Ingolstadt." in (
        messages[1].content
    )
    assert messages[1].content.endswith("Question: Where was the creature made?")


def test_build_rag_qa_messages_rejects_empty_hits() -> None:
    with pytest.raises(ValueError, match="hits must be non-empty"):
        build_rag_qa_messages("Question?", [])


def test_build_chapter_paragraph_messages_includes_context_when_provided() -> None:
    hit = _make_hit("1661:1:0", "Holmes sat beside the fire.", book_id="1661")

    messages = build_chapter_paragraph_messages(
        chapter_title="A Strange Visitor",
        outline_line="Holmes questions the newcomer about Ingolstadt.",
        previous_paragraph="Rain lashed Baker Street.",
        hits=[hit],
    )

    content = messages[1].content
    assert "Chapter title: A Strange Visitor" in content
    assert (
        "Previous paragraph (continue from here, do NOT repeat it):\nRain lashed Baker Street."
        in content
    )
    assert "[1661 | CHAPTER I | 1661:1:0]" in content
    assert "Holmes questions the newcomer about Ingolstadt." in content


def test_build_chapter_paragraph_messages_includes_book_titles() -> None:
    messages = build_chapter_paragraph_messages(
        chapter_title="Voyage",
        outline_line="Set sail.",
        book_titles=("Treasure Island", "Summer Cruising in the South Seas"),
    )

    assert (
        "Books to blend: Treasure Island; Summer Cruising in the South Seas"
        in messages[1].content
    )


def test_build_chapter_paragraph_messages_omits_optional_sections() -> None:
    messages = build_chapter_paragraph_messages(
        chapter_title="Opening",
        outline_line="Set the scene at dusk.",
    )

    assert "Previous paragraph:" not in messages[1].content
    assert "Reference passages:" not in messages[1].content


@pytest.mark.parametrize(
    ("builder_name", "kwargs", "expected_error"),
    [
        ("zero_shot", {"question": "   "}, "question must be non-empty"),
        (
            "rag",
            {"question": "   ", "hits": [_make_hit("84:0:1", "text")]},
            "question must be non-empty",
        ),
        (
            "chapter",
            {"chapter_title": " ", "outline_line": "Line."},
            "chapter_title must be non-empty",
        ),
        (
            "chapter",
            {"chapter_title": "Title", "outline_line": "  "},
            "outline_line must be non-empty",
        ),
    ],
)
def test_prompt_builders_reject_blank_required_fields(
    builder_name: str,
    kwargs: dict[str, object],
    expected_error: str,
) -> None:
    builders = {
        "zero_shot": build_zero_shot_qa_messages,
        "rag": build_rag_qa_messages,
        "chapter": build_chapter_paragraph_messages,
    }
    with pytest.raises(ValueError, match=expected_error):
        builders[builder_name](**kwargs)  # type: ignore[operator]
