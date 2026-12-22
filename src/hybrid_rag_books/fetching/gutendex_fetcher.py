"""Gutendex API implementation of the BookFetcher protocol (ADR-007)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from hybrid_rag_books.fetching.base import BookRecord, PopularityGroup
from hybrid_rag_books.fetching.common import (
    MAX_BOOKS_PER_AUTHOR,
    MAX_WORDS,
    MIN_WORDS,
    HttpGet,
    count_body_words,
    is_excluded_title,
    is_valid_book_id,
    matches_popularity_group,
    save_book,
    urllib_get,
    validate_fetch_args,
)

GUTENDEX_BASE_URL = "https://gutendex.com/books/?languages=en&copyright=false"
_CHARSET_RE = re.compile(r"charset=([a-zA-Z0-9._-]+)", re.I)
logger = logging.getLogger(__name__)


class GutendexFetcher:
    """Fetches, filters, and saves balanced books via the Gutendex API."""

    def __init__(self, http_get: HttpGet | None = None) -> None:
        self._http_get: HttpGet = urllib_get if http_get is None else http_get

    def fetch_group(
        self,
        *,
        group: PopularityGroup,
        target_count: int,
        books_dir: Path,
        start_url: str | None = None,
    ) -> list[BookRecord]:
        """Download up to target_count valid books belonging to a popularity group."""
        validate_fetch_args(group, target_count)
        books_dir.mkdir(parents=True, exist_ok=True)
        url: str | None = start_url or _default_start_url(group)
        records: list[BookRecord] = []
        author_counts: dict[str, int] = {}
        seen_ids: set[str] = set()
        visited_pages: set[str] = set()

        # TODO(ADR-007): Add polite request delay and retry/backoff wrapper for live API runs.
        while url and len(records) < target_count and url not in visited_pages:
            visited_pages.add(url)
            payload = json.loads(self._http_get(url).decode("utf-8"))
            for item in payload.get("results", []):
                if len(records) >= target_count:
                    break
                record = self._try_fetch_book(item, group, books_dir, author_counts, seen_ids)
                if record is not None:
                    seen_ids.add(record.book_id)
                    records.append(record)
                    author_counts[record.author] = author_counts.get(record.author, 0) + 1
                    logger.info(
                        "[%s %d/%d] id=%s dl=%d words=%d | %s",
                        group.value,
                        len(records),
                        target_count,
                        record.book_id,
                        record.download_count,
                        record.word_count,
                        record.title,
                    )
            url = payload.get("next")
        return records

    def _try_fetch_book(
        self,
        item: dict[str, Any],
        group: PopularityGroup,
        books_dir: Path,
        author_counts: dict[str, int],
        seen_ids: set[str],
    ) -> BookRecord | None:
        book_id = _parse_book_id(item.get("id"))
        if book_id is None or book_id in seen_ids:
            return None

        title = str(item.get("title", "")).strip()
        if is_excluded_title(title):
            return None

        downloads = _parse_download_count(item.get("download_count"))
        if downloads is None or not matches_popularity_group(downloads, group):
            return None

        authors = item.get("authors") or []
        author = str(authors[0].get("name", "Unknown")).strip() if authors else "Unknown"
        if author_counts.get(author, 0) >= MAX_BOOKS_PER_AUTHOR:
            return None

        source_url, charset = _select_text_format(item.get("formats") or {})
        if source_url is None:
            return None

        raw_bytes = self._http_get(source_url)
        word_count = count_body_words(raw_bytes, charset)
        if not MIN_WORDS <= word_count <= MAX_WORDS:
            return None

        return save_book(
            book_id=book_id,
            title=title,
            author=author,
            group=group,
            downloads=downloads,
            source_url=source_url,
            raw_bytes=raw_bytes,
            word_count=word_count,
            books_dir=books_dir,
        )


def _select_text_format(formats: dict[str, str]) -> tuple[str | None, str | None]:
    for preferred in ("text/plain; charset=utf-8", "text/plain; charset=us-ascii", "text/plain"):
        for mime, url in formats.items():
            clean_url = url.lower().split("?", 1)[0]
            if mime.lower().startswith(preferred) and not clean_url.endswith(".zip"):
                match = _CHARSET_RE.search(mime)
                return url, match.group(1) if match else None
    return None, None


def _parse_book_id(raw_id: Any) -> str | None:
    if isinstance(raw_id, bool) or raw_id is None:
        return None
    text = str(raw_id).strip()
    return text if is_valid_book_id(text) else None


def _parse_download_count(raw_downloads: Any) -> int | None:
    if isinstance(raw_downloads, bool) or not isinstance(raw_downloads, int):
        return None
    return raw_downloads if raw_downloads >= 0 else None


def _default_start_url(group: PopularityGroup) -> str:
    # Gutendex has no least-popular sort; ascending ID deterministically samples low-download books.
    sort = "popular" if group is PopularityGroup.FAMOUS else "ascending"
    return f"{GUTENDEX_BASE_URL}&sort={sort}"
