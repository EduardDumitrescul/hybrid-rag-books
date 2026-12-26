"""Comparable benchmark systems (IR, Zero-Shot LLM, RAG)."""

from hybrid_rag_books.systems.base import AnswerResult, BenchmarkSystem, ChapterResult
from hybrid_rag_books.systems.ir_system import NOT_FOUND_TEXT, IRSystem
from hybrid_rag_books.systems.rag_system import RAGSystem
from hybrid_rag_books.systems.zero_shot import ZeroShotLLMSystem

__all__ = [
    "NOT_FOUND_TEXT",
    "AnswerResult",
    "BenchmarkSystem",
    "ChapterResult",
    "IRSystem",
    "RAGSystem",
    "ZeroShotLLMSystem",
]
