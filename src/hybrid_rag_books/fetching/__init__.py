"""Public-domain book fetching contracts and implementations."""

from hybrid_rag_books.fetching.base import (
    BookFetcher,
    BookRecord,
    PopularityGroup,
    write_corpus_manifest,
)
from hybrid_rag_books.fetching.common import HttpGet
from hybrid_rag_books.fetching.gutenberg_catalog_fetcher import GutenbergCatalogFetcher
from hybrid_rag_books.fetching.gutendex_fetcher import GutendexFetcher

__all__ = [
    "BookFetcher",
    "BookRecord",
    "GutenbergCatalogFetcher",
    "GutendexFetcher",
    "HttpGet",
    "PopularityGroup",
    "write_corpus_manifest",
]
