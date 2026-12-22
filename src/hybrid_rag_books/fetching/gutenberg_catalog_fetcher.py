"""Direct Project Gutenberg catalog fetcher implementing BookFetcher."""

from __future__ import annotations

import csv
import io
import logging
import re
from pathlib import Path
from urllib.error import HTTPError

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

CATALOG_CSV_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
EBOOK_PAGE_URL = "https://www.gutenberg.org/ebooks/{book_id}"
EBOOK_TEXT_URL = "https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
_DOWNLOADS_RE = re.compile(r"(\d[\d,]*)\s+downloads?\s+in\s+the\s+last\s+30\s+days", re.I)
logger = logging.getLogger(__name__)


class GutenbergCatalogFetcher:
    """Fetches books using Gutenberg's catalog CSV and direct ebook pages."""

    def __init__(
        self,
        http_get: HttpGet | None = None,
        catalog_url: str = CATALOG_CSV_URL,
    ) -> None:
        self._http_get: HttpGet = urllib_get if http_get is None else http_get
        self._catalog_url = catalog_url

    def fetch_group(
        self,
        *,
        group: PopularityGroup,
        target_count: int,
        books_dir: Path,
    ) -> list[BookRecord]:
        """Download up to target_count valid books from the Gutenberg catalog."""
        validate_fetch_args(group, target_count)
        books_dir.mkdir(parents=True, exist_ok=True)
        catalog_text = self._http_get(self._catalog_url).decode("utf-8", errors="replace")

        rows = list(csv.DictReader(io.StringIO(catalog_text)))
        if group is PopularityGroup.LITTLE_KNOWN:
            # Start mid-catalog: early IDs are classics and newest IDs spike from release feeds.
            mid = len(rows) // 2
            rows = rows[mid:] + rows[:mid]

        records: list[BookRecord] = []
        author_counts: dict[str, int] = {}
        seen_ids: set[str] = set()
        for row in rows:
            if len(records) >= target_count:
                break
            record = self._try_fetch_row(row, group, books_dir, author_counts, seen_ids)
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
        return records

    def _try_fetch_row(
        self,
        row: dict[str, str | None],
        group: PopularityGroup,
        books_dir: Path,
        author_counts: dict[str, int],
        seen_ids: set[str],
    ) -> BookRecord | None:
        if (row.get("Type") or "").strip() != "Text":
            return None
        if (row.get("Language") or "").strip().lower() != "en":
            return None

        book_id = (row.get("Text#") or "").strip()
        if not is_valid_book_id(book_id) or book_id in seen_ids:
            return None

        title_lines = (row.get("Title") or "").strip().splitlines()
        title = title_lines[0].strip() if title_lines else ""
        if is_excluded_title(title):
            return None

        author = (row.get("Authors") or "Unknown").split(";")[0].strip() or "Unknown"
        if author_counts.get(author, 0) >= MAX_BOOKS_PER_AUTHOR:
            return None

        downloads = _fetch_download_count(self._http_get, book_id)
        if downloads is None or not matches_popularity_group(downloads, group):
            return None

        source_url = EBOOK_TEXT_URL.format(book_id=book_id)
        try:
            raw_bytes = self._http_get(source_url)
        except HTTPError as exc:
            if exc.code == 404:
                logger.warning("Skipping missing book text for id=%s (%s)", book_id, source_url)
                return None
            raise
        word_count = count_body_words(raw_bytes)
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


def _fetch_download_count(http_get: HttpGet, book_id: str) -> int | None:
    html = http_get(EBOOK_PAGE_URL.format(book_id=book_id)).decode("utf-8", errors="replace")
    match = _DOWNLOADS_RE.search(html)
    return int(match.group(1).replace(",", "")) if match else None
