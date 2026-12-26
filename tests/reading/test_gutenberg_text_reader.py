"""Deterministic unit tests for GutenbergTextReader."""

from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_rag_books.reading import BookChapter, GutenbergTextReader


def test_read_strips_boilerplate_and_splits_chapters(tmp_path: Path) -> None:
    book_file = tmp_path / "1.txt"
    book_file.write_text(
        "Preamble\r\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK DEMO ***\r\n\r\n\r\n"
        "CHAPTER I. The Beginning\r\nFirst line.\r\n\r\n\r\n"
        "CHAPTER II. The End\r\nSecond line.\r\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK DEMO ***\r\n"
        "Footer license",
        encoding="utf-8",
    )

    doc = GutenbergTextReader().read("1", book_file)

    assert doc.book_id == "1"
    assert doc.chapters == (
        BookChapter(title="CHAPTER I. The Beginning", text="First line."),
        BookChapter(title="CHAPTER II. The End", text="Second line."),
    )


def test_read_preserves_front_matter_before_first_chapter(tmp_path: Path) -> None:
    book_file = tmp_path / "5.txt"
    book_file.write_text(
        "A short prologue.\n\nCHAPTER I\nBody text.",
        encoding="utf-8",
    )

    doc = GutenbergTextReader().read("5", book_file)

    assert doc.chapters == (
        BookChapter(title="Front Matter", text="A short prologue."),
        BookChapter(title="CHAPTER I", text="Body text."),
    )


@pytest.mark.parametrize(
    ("raw_heading", "expected_title"),
    [
        ("CHAPTER 1", "CHAPTER 1"),
        ("Chapter I", "Chapter I"),
        ("    CHAPTER III", "CHAPTER III"),
        ("BOOK II", "BOOK II"),
        ("PART IV. Finale", "PART IV. Finale"),
        ("Letter 3", "Letter 3"),
        ("II. A Quiet Night", "II. A Quiet Night"),
        ("IV", "IV"),
        ("I. Opening", "I. Opening"),
        ("XII.  THE RETURN                   238", "XII.  THE RETURN"),
    ],
)
def test_read_recognizes_supported_heading_formats(
    tmp_path: Path,
    raw_heading: str,
    expected_title: str,
) -> None:
    book_file = tmp_path / "6.txt"
    book_file.write_text(f"{raw_heading}\n\nSome prose.", encoding="utf-8")

    doc = GutenbergTextReader().read("6", book_file)

    assert doc.chapters == (BookChapter(title=expected_title, text="Some prose."),)


@pytest.mark.parametrize(
    "content",
    [
        "He wrote a letter.\n\npart 2 of the letter was missing.",
        "See\nCHAPTER 2 for details.",
        "Opening line.\n\nI told him the squire was liberal.\n\nNext line.",
        "Dialogue.\n\nI says:\n\nMore dialogue.",
    ],
)
def test_read_ignores_non_standalone_chapter_mentions(tmp_path: Path, content: str) -> None:
    book_file = tmp_path / "7.txt"
    book_file.write_text(content, encoding="utf-8")

    doc = GutenbergTextReader().read("7", book_file)

    assert doc.chapters == (BookChapter(title="Full Text", text=content),)


def test_read_normalizes_standalone_carriage_returns(tmp_path: Path) -> None:
    book_file = tmp_path / "8.txt"
    book_file.write_bytes(b"CHAPTER I\rFirst line.\r\rCHAPTER II\rSecond line.")

    doc = GutenbergTextReader().read("8", book_file)

    assert doc.chapters == (
        BookChapter(title="CHAPTER I", text="First line."),
        BookChapter(title="CHAPTER II", text="Second line."),
    )


def test_read_falls_back_to_full_text_for_headings_only(tmp_path: Path) -> None:
    book_file = tmp_path / "9.txt"
    book_file.write_text("CHAPTER I\n\nCHAPTER II", encoding="utf-8")

    doc = GutenbergTextReader().read("9", book_file)

    assert doc.chapters == (BookChapter(title="Full Text", text="CHAPTER I\n\nCHAPTER II"),)


def test_read_raises_for_empty_book_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="book_id must be non-empty"):
        GutenbergTextReader().read("  ", tmp_path / "any.txt")


def test_read_raises_for_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Book file not found"):
        GutenbergTextReader().read("3", tmp_path / "missing.txt")


def test_read_raises_for_empty_body_after_stripping(tmp_path: Path) -> None:
    book_file = tmp_path / "4.txt"
    book_file.write_text(
        "*** START OF THIS PROJECT GUTENBERG EBOOK EMPTY ***\n   \n"
        "*** END OF THIS PROJECT GUTENBERG EBOOK EMPTY ***\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="empty after cleaning"):
        GutenbergTextReader().read("4", book_file)
