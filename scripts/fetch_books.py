"""CLI script to fetch a balanced corpus of famous and little-known books."""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from urllib.error import HTTPError

from hybrid_rag_books.fetching import (
    GutenbergCatalogFetcher,
    GutendexFetcher,
    PopularityGroup,
    write_corpus_manifest,
)
from hybrid_rag_books.fetching.common import urllib_get

DEFAULT_BOOKS_DIR = Path("books")
DEFAULT_MANIFEST_PATH = Path("data/manifest.json")
FAMOUS_START_URL = "https://gutendex.com/books/?languages=en&copyright=false"
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for corpus fetching."""
    parser = argparse.ArgumentParser(
        description="Fetch famous and little-known public-domain books."
    )
    parser.add_argument("--famous", type=int, default=60, help="Number of famous books to fetch.")
    parser.add_argument(
        "--little-known",
        type=int,
        default=60,
        help="Number of little-known books to fetch.",
    )
    parser.add_argument(
        "--books-dir",
        type=Path,
        default=DEFAULT_BOOKS_DIR,
        help="Output directory for downloaded book files.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Output path for the corpus manifest JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Fetch both popularity groups and write a deterministic corpus manifest."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    if args.famous < 0 or args.little_known < 0:
        raise ValueError("Book counts must be non-negative.")

    http_get = _make_cached_resilient_get(args.books_dir)
    records = []
    if args.famous:
        logger.info("Fetching %d famous books via Gutendex...", args.famous)
        records.extend(
            GutendexFetcher(http_get=http_get).fetch_group(
                group=PopularityGroup.FAMOUS,
                target_count=args.famous,
                books_dir=args.books_dir,
                start_url=FAMOUS_START_URL,
            )
        )
    if args.little_known:
        logger.info("Fetching %d little-known books via Gutenberg catalog...", args.little_known)
        records.extend(
            GutenbergCatalogFetcher(http_get=http_get).fetch_group(
                group=PopularityGroup.LITTLE_KNOWN,
                target_count=args.little_known,
                books_dir=args.books_dir,
            )
        )

    write_corpus_manifest(records, args.manifest_path)
    logger.info("Saved %d books and wrote manifest to %s", len(records), args.manifest_path)
    return 0


_BOOK_ID_FROM_URL_RE = re.compile(r"/(\d+)\.txt$|/pg(\d+)\.txt$")


def _make_cached_resilient_get(books_dir: Path, retries: int = 3):
    def _get(url: str) -> bytes:
        match = _BOOK_ID_FROM_URL_RE.search(url)
        if match:
            book_id = match.group(1) or match.group(2)
            local_path = books_dir / f"{book_id}.txt"
            if local_path.exists():
                return local_path.read_bytes()

        for attempt in range(retries):
            try:
                return urllib_get(url)
            except HTTPError as exc:
                if exc.code == 404 or attempt == retries - 1:
                    raise
                logger.warning("Retry %d/%d for %s (%s)", attempt + 1, retries - 1, url, exc)
                time.sleep(2 * (attempt + 1))
            except Exception as exc:
                if attempt == retries - 1:
                    raise
                logger.warning("Retry %d/%d for %s (%s)", attempt + 1, retries - 1, url, exc)
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("Unreachable retry state")

    return _get


if __name__ == "__main__":
    sys.exit(main())
