"""Book indexing contracts and sparse/dense index implementations."""

from hybrid_rag_books.indexing.base import SearchHit, SparseIndex
from hybrid_rag_books.indexing.bm25_index import BM25Index

__all__ = ["BM25Index", "SearchHit", "SparseIndex"]
