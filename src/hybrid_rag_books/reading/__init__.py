"""Book reading and text-cleaning contracts and implementations."""

from hybrid_rag_books.reading.base import BookChapter, BookDocument, BookReader
from hybrid_rag_books.reading.gutenberg_text_reader import GutenbergTextReader

__all__ = ["BookChapter", "BookDocument", "BookReader", "GutenbergTextReader"]
