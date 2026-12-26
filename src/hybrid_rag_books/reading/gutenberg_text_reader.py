"""Plain-text Project Gutenberg book reader with boilerplate stripping."""

from __future__ import annotations

import re
from pathlib import Path

from hybrid_rag_books.fetching.common import strip_gutenberg_boilerplate
from hybrid_rag_books.reading.base import BookChapter, BookDocument

# Match explicit Chapter/Book/Part/Letter headings or standalone Roman numeral headings.
# Requires either a newline + capitalized title line (e.g. "I\nThe Old Sea-dog"), a dot
# after single-letter numerals (e.g. "I. Opening"), or 2+ chars (e.g. "II", "XII") so
# first-person narrative lines starting with "I " are never misclassified as chapters.
_CHAPTER_RE = re.compile(
    r"(?:\A|\n\n)[ \t]*"
    r"((?:(?:CHAPTER|Chapter|BOOK|Book|PART|Part|LETTER|Letter)\s+[IVXLCDM\d]+\b[^\n]*)"
    r"|(?:(?:[IVXLCDM]{1,7}\.?(?:\n[ \t]*[A-Z][^\n]{0,59})"
    r"|(?:[IVXLCDM]{1,7}\.|[IVXLCDM]{2,7})(?:[ \t]+[A-Z][^\n]{0,59})?)(?=\n\n)))"
)
_TRAILING_PAGE_NUM_RE = re.compile(r"[ \t]{2,}\d+\s*$")


class GutenbergTextReader:
    """Reads a UTF-8 plain-text Gutenberg file into normalized chapters."""

    def read(self, book_id: str, path: Path) -> BookDocument:
        """Read, strip boilerplate, normalize newlines, and split into chapters."""
        if not book_id.strip():
            raise ValueError("book_id must be non-empty.")
        if not path.exists():
            raise FileNotFoundError(f"Book file not found: {path}")

        raw = path.read_text(encoding="utf-8", errors="replace")
        normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
        body = re.sub(r"\n{3,}", "\n\n", strip_gutenberg_boilerplate(normalized)).strip()
        if not body:
            raise ValueError(f"Book file is empty after cleaning: {path}")

        return BookDocument(book_id=book_id, chapters=_split_chapters(body))


def _split_chapters(text: str) -> tuple[BookChapter, ...]:
    matches = list(_CHAPTER_RE.finditer(text))
    if not matches:
        return (BookChapter(title="Full Text", text=text),)

    chapters: list[BookChapter] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        chapters.append(BookChapter(title="Front Matter", text=preamble))

    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[match.end(1) : end].strip()
        if body:
            title = _TRAILING_PAGE_NUM_RE.sub("", match.group(1).strip()).strip()
            chapters.append(BookChapter(title=title, text=body))
    return tuple(chapters) if chapters else (BookChapter(title="Full Text", text=text),)
