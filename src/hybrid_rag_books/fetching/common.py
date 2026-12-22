"""Shared constants, validation, HTTP, and Gutenberg helpers for book fetchers."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from hybrid_rag_books.fetching.base import BookRecord, PopularityGroup

WORDS_PER_PAGE = 300
MIN_WORDS = 100 * WORDS_PER_PAGE
MAX_WORDS = 400 * WORDS_PER_PAGE
FAMOUS_MIN_DOWNLOADS = 20_000
LITTLE_KNOWN_MAX_DOWNLOADS = 500
MAX_BOOKS_PER_AUTHOR = 2
USER_AGENT = "hybrid-rag-books/0.1 (academic IRTM benchmark)"

_START_MARKER = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
_END_MARKER = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
_EXCLUDED_TITLE_TERMS = ("dictionary", "encyclopedia", "anthology", "complete works")


class HttpGet(Protocol):
    """Minimal HTTP GET dependency for deterministic fetching tests."""

    def __call__(self, url: str) -> bytes: ...


def urllib_get(url: str, timeout: float = 30.0) -> bytes:
    """Fetch raw bytes from an HTTP(S) URL using stdlib urllib."""
    scheme = urlparse(url).scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme: {url!r}")
    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout}")
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return bytes(resp.read())


def validate_fetch_args(group: PopularityGroup, target_count: int) -> None:
    """Fail fast on invalid popularity group or non-positive target count."""
    if not isinstance(group, PopularityGroup):
        raise ValueError(f"Unsupported popularity group: {group!r}")
    if target_count <= 0:
        raise ValueError(f"target_count must be positive, got {target_count}")


def is_valid_book_id(book_id: str) -> bool:
    """Return True when book_id is a positive ASCII numeric string."""
    return book_id.isascii() and book_id.isdigit() and int(book_id) > 0


def is_excluded_title(title: str) -> bool:
    """Return True for empty titles or excluded anthology/reference works."""
    return not title or any(term in title.lower() for term in _EXCLUDED_TITLE_TERMS)


def matches_popularity_group(downloads: int, group: PopularityGroup) -> bool:
    """Return True when download_count falls inside the configured group band."""
    if group is PopularityGroup.FAMOUS:
        return downloads >= FAMOUS_MIN_DOWNLOADS
    return downloads <= LITTLE_KNOWN_MAX_DOWNLOADS


def strip_gutenberg_boilerplate(text: str) -> str:
    """Strip standard Project Gutenberg start/end boilerplate markers."""
    start = _START_MARKER.search(text)
    if start:
        text = text[start.end() :]
    end = _END_MARKER.search(text)
    if end:
        text = text[: end.start()]
    return text.strip()


def count_body_words(raw_bytes: bytes, charset: str | None = None) -> int:
    """Decode raw bytes, strip Gutenberg boilerplate, and count body words."""
    return len(strip_gutenberg_boilerplate(_decode_text(raw_bytes, charset)).split())


def save_book(
    *,
    book_id: str,
    title: str,
    author: str,
    group: PopularityGroup,
    downloads: int,
    source_url: str,
    raw_bytes: bytes,
    word_count: int,
    books_dir: Path,
) -> BookRecord:
    """Persist raw book bytes and return its immutable BookRecord."""
    (books_dir / f"{book_id}.txt").write_bytes(raw_bytes)
    return BookRecord(
        book_id=book_id,
        title=title,
        author=author,
        popularity_group=group,
        download_count=downloads,
        word_count=word_count,
        estimated_pages=round(word_count / WORDS_PER_PAGE),
        source_url=source_url,
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )


def _decode_text(raw_bytes: bytes, charset: str | None) -> str:
    encoding = charset or "utf-8"
    try:
        return raw_bytes.decode(encoding)
    except (LookupError, UnicodeDecodeError):
        return raw_bytes.decode("utf-8", errors="replace")
