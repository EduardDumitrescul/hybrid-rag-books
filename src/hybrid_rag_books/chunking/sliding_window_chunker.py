"""Word-based sliding-window chunker preserving exact character spans."""

from __future__ import annotations

import re

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.reading.base import BookChapter, BookDocument

_WORD_SPAN_RE = re.compile(r"\S+")


class SlidingWindowChunker:
    """Splits each chapter into overlapping word windows with provenance."""

    def __init__(self, chunk_words: int = 320, overlap_words: int = 60) -> None:
        if chunk_words <= 0:
            raise ValueError(f"chunk_words must be positive, got {chunk_words}")
        if not 0 <= overlap_words < chunk_words:
            raise ValueError(f"overlap_words must be in [0, chunk_words), got {overlap_words}")
        self._chunk_words = chunk_words
        self._overlap_words = overlap_words

    def chunk(self, doc: BookDocument) -> list[Chunk]:
        """Chunk all chapters of doc into overlapping Chunk records."""
        step = self._chunk_words - self._overlap_words
        chunks: list[Chunk] = []
        for chapter_idx, chapter in enumerate(doc.chapters):
            chunks.extend(self._chunk_chapter(doc.book_id, chapter_idx, chapter, step))
        return chunks

    def _chunk_chapter(
        self,
        book_id: str,
        chapter_idx: int,
        chapter: BookChapter,
        step: int,
    ) -> list[Chunk]:
        spans = list(_WORD_SPAN_RE.finditer(chapter.text))
        if not spans:
            return []

        result: list[Chunk] = []
        for window_idx, start_idx in enumerate(range(0, len(spans), step)):
            end_idx = min(start_idx + self._chunk_words, len(spans))
            start_char = spans[start_idx].start()
            end_char = spans[end_idx - 1].end()
            result.append(
                Chunk(
                    chunk_id=f"{book_id}:{chapter_idx}:{window_idx}",
                    book_id=book_id,
                    chapter=chapter.title,
                    text=chapter.text[start_char:end_char],
                    start_char=start_char,
                    end_char=end_char,
                )
            )
            if end_idx == len(spans):
                break
        return result
