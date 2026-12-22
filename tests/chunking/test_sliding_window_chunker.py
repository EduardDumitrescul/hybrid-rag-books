"""Deterministic unit tests for SlidingWindowChunker."""

from __future__ import annotations

import pytest

from hybrid_rag_books.chunking import SlidingWindowChunker
from hybrid_rag_books.reading import BookChapter, BookDocument


def test_chunk_creates_overlapping_windows_with_exact_spans() -> None:
    text = " ".join(f"w{i}" for i in range(10))
    doc = BookDocument(book_id="42", chapters=(BookChapter(title="CHAPTER I", text=text),))

    chunks = SlidingWindowChunker(chunk_words=4, overlap_words=2).chunk(doc)

    assert [c.chunk_id for c in chunks] == ["42:0:0", "42:0:1", "42:0:2", "42:0:3"]
    assert [c.text for c in chunks] == [
        "w0 w1 w2 w3",
        "w2 w3 w4 w5",
        "w4 w5 w6 w7",
        "w6 w7 w8 w9",
    ]
    assert all(text[c.start_char : c.end_char] == c.text for c in chunks)
    assert all(c.chapter == "CHAPTER I" and c.book_id == "42" for c in chunks)


def test_chunk_handles_chapter_shorter_than_window() -> None:
    doc = BookDocument(book_id="7", chapters=(BookChapter(title="Full Text", text="one two"),))

    chunks = SlidingWindowChunker(chunk_words=10, overlap_words=2).chunk(doc)

    assert len(chunks) == 1
    assert chunks[0].text == "one two"
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == 7


def test_chunk_skips_whitespace_only_chapters() -> None:
    doc = BookDocument(
        book_id="9",
        chapters=(
            BookChapter(title="Empty", text="   \n\t  "),
            BookChapter(title="Real", text="alpha beta"),
        ),
    )

    chunks = SlidingWindowChunker(chunk_words=5, overlap_words=1).chunk(doc)

    assert [c.chunk_id for c in chunks] == ["9:1:0"]
    assert [c.chapter for c in chunks] == ["Real"]


@pytest.mark.parametrize(
    ("chunk_words", "overlap_words", "expected_error"),
    [
        (0, 0, "chunk_words must be positive"),
        (-5, 0, "chunk_words must be positive"),
        (4, -1, "overlap_words must be in"),
        (4, 4, "overlap_words must be in"),
        (4, 5, "overlap_words must be in"),
    ],
)
def test_chunker_rejects_invalid_window_params(
    chunk_words: int,
    overlap_words: int,
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        SlidingWindowChunker(chunk_words=chunk_words, overlap_words=overlap_words)
