"""Book indexing contracts and sparse/dense index implementations."""

from hybrid_rag_books.indexing.base import Embedder, SearchHit, SparseIndex
from hybrid_rag_books.indexing.bm25_index import BM25Index
from hybrid_rag_books.indexing.dense_index import DenseIndex

__all__ = ["BM25Index", "DenseIndex", "Embedder", "SearchHit", "SparseIndex"]
