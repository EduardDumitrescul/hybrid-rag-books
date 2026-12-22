"""Deterministic unit tests for GutenbergCatalogFetcher."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.error import HTTPError

import pytest

from hybrid_rag_books.fetching import GutenbergCatalogFetcher, PopularityGroup

_HEADER = "Text#,Type,Issued,Title,Language,Authors,Subjects,LoCC,Bookshelves\n"


def _make_gutenberg_text(word_count: int) -> bytes:
    body = " ".join(["word"] * word_count)
    return (
        "*** START OF THE PROJECT GUTENBERG EBOOK SAMPLE ***\n"
        f"{body}\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK SAMPLE ***\n"
    ).encode()


def _make_ebook_html(downloads: int) -> bytes:
    return f"<tr><td>{downloads:,} downloads in the last 30 days.</td></tr>".encode()


def test_fetch_group_saves_matching_little_known_book(tmp_path: Path) -> None:
    catalog = (
        _HEADER
        + '501,Text,2000-01-01,Obscure Tale,en,"Jane Doe; Editor",Fiction,PR,Novels\n'
    ).encode("utf-8")
    raw_book = _make_gutenberg_text(35_000)
    responses = {
        "https://catalog.test/pg_catalog.csv": catalog,
        "https://www.gutenberg.org/ebooks/501": _make_ebook_html(12),
        "https://www.gutenberg.org/cache/epub/501/pg501.txt": raw_book,
    }
    fetcher = GutenbergCatalogFetcher(
        http_get=lambda url: responses[url],
        catalog_url="https://catalog.test/pg_catalog.csv",
    )

    records = fetcher.fetch_group(
        group=PopularityGroup.LITTLE_KNOWN,
        target_count=1,
        books_dir=tmp_path / "books",
    )

    assert len(records) == 1
    record = records[0]
    assert record.book_id == "501"
    assert record.author == "Jane Doe"
    assert record.download_count == 12
    assert record.estimated_pages == 117
    assert record.sha256 == hashlib.sha256(raw_book).hexdigest()
    assert (tmp_path / "books" / "501.txt").read_bytes() == raw_book


@pytest.mark.parametrize(
    ("row", "downloads", "word_count"),
    [
        ("1,Audio,2000-01-01,Audio Book,en,A,S,L,B\n", 10, 40_000),
        ("2,Text,2000-01-01,Livre,fr,A,S,L,B\n", 10, 40_000),
        ("../evil,Text,2000-01-01,Bad ID,en,A,S,L,B\n", 10, 40_000),
        ("3,Text,2000-01-01,A Dictionary,en,A,S,L,B\n", 10, 40_000),
        ("6,Text,2000-01-01,   ,en,A,S,L,B\n", 10, 40_000),
        ("4,Text,2000-01-01,Too Popular,en,A,S,L,B\n", 501, 40_000),
        ("5,Text,2000-01-01,Too Short,en,A,S,L,B\n", 10, 29_999),
    ],
)
def test_fetch_group_filters_ineligible_rows(
    tmp_path: Path,
    row: str,
    downloads: int,
    word_count: int,
) -> None:
    book_id = row.split(",", 1)[0]
    catalog = (_HEADER + row).encode("utf-8")
    responses = {
        "https://catalog.test/pg_catalog.csv": catalog,
        f"https://www.gutenberg.org/ebooks/{book_id}": _make_ebook_html(downloads),
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt": _make_gutenberg_text(
            word_count
        ),
    }
    fetcher = GutenbergCatalogFetcher(
        http_get=lambda url: responses[url],
        catalog_url="https://catalog.test/pg_catalog.csv",
    )

    records = fetcher.fetch_group(
        group=PopularityGroup.LITTLE_KNOWN,
        target_count=1,
        books_dir=tmp_path / "books",
    )

    assert records == []


def test_fetch_group_skips_book_when_download_count_missing(tmp_path: Path) -> None:
    catalog = (_HEADER + "7,Text,2000-01-01,No Stats,en,Author,S,L,B\n").encode("utf-8")
    responses = {
        "https://catalog.test/pg_catalog.csv": catalog,
        "https://www.gutenberg.org/ebooks/7": b"<html>No count here</html>",
    }
    fetcher = GutenbergCatalogFetcher(
        http_get=lambda url: responses[url],
        catalog_url="https://catalog.test/pg_catalog.csv",
    )

    records = fetcher.fetch_group(
        group=PopularityGroup.LITTLE_KNOWN,
        target_count=1,
        books_dir=tmp_path / "books",
    )

    assert records == []


def test_fetch_group_parses_comma_downloads_for_famous(tmp_path: Path) -> None:
    catalog = (_HEADER + "9,Text,2000-01-01,Classic Novel,en,Author,S,L,B\n").encode()
    raw_book = _make_gutenberg_text(35_000)
    responses = {
        "https://catalog.test/pg_catalog.csv": catalog,
        "https://www.gutenberg.org/ebooks/9": _make_ebook_html(26_500),
        "https://www.gutenberg.org/cache/epub/9/pg9.txt": raw_book,
    }
    fetcher = GutenbergCatalogFetcher(
        http_get=lambda url: responses[url],
        catalog_url="https://catalog.test/pg_catalog.csv",
    )

    records = fetcher.fetch_group(
        group=PopularityGroup.FAMOUS,
        target_count=1,
        books_dir=tmp_path / "books",
    )

    assert len(records) == 1
    assert records[0].download_count == 26_500


def test_fetch_group_deduplicates_ids_and_caps_author(tmp_path: Path) -> None:
    catalog = (
        _HEADER
        + "1,Text,2000-01-01,Book One,en,Other Author,S,L,B\n"
        + "2,Text,2000-01-01,Book Two,en,Same Author,S,L,B\n"
        + "3,Text,2000-01-01,Book Three,en,Same Author,S,L,B\n"
        + "4,Text,2000-01-01,Book Four,en,Same Author,S,L,B\n"
        + "4,Text,2000-01-01,Book Four Dup,en,Same Author,S,L,B\n"
    ).encode()
    raw_book = _make_gutenberg_text(35_000)
    responses = {"https://catalog.test/pg_catalog.csv": catalog}
    for bid in (1, 2, 3, 4):
        responses[f"https://www.gutenberg.org/ebooks/{bid}"] = _make_ebook_html(10)
        responses[f"https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt"] = raw_book
    fetcher = GutenbergCatalogFetcher(
        http_get=lambda url: responses[url],
        catalog_url="https://catalog.test/pg_catalog.csv",
    )

    records = fetcher.fetch_group(
        group=PopularityGroup.LITTLE_KNOWN,
        target_count=3,
        books_dir=tmp_path / "books",
    )

    # Mid-catalog rotation starts at index 2: 3 -> 4 -> 4 (dup) -> 1 -> 2 (author cap).
    assert [r.book_id for r in records] == ["3", "4", "1"]


def test_fetch_group_skips_missing_book_text_on_404(tmp_path: Path) -> None:
    catalog = (_HEADER + "7,Text,2000-01-01,Missing Txt,en,Author,S,L,B\n").encode()
    responses = {
        "https://catalog.test/pg_catalog.csv": catalog,
        "https://www.gutenberg.org/ebooks/7": _make_ebook_html(10),
    }

    def fake_get(url: str) -> bytes:
        if url.endswith("pg7.txt"):
            raise HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]
        return responses[url]

    fetcher = GutenbergCatalogFetcher(
        http_get=fake_get,
        catalog_url="https://catalog.test/pg_catalog.csv",
    )

    records = fetcher.fetch_group(
        group=PopularityGroup.LITTLE_KNOWN,
        target_count=1,
        books_dir=tmp_path / "books",
    )

    assert records == []


def test_fetch_group_rejects_non_positive_target(tmp_path: Path) -> None:
    fetcher = GutenbergCatalogFetcher(http_get=lambda _: b"")

    with pytest.raises(ValueError, match="target_count must be positive"):
        fetcher.fetch_group(
            group=PopularityGroup.LITTLE_KNOWN,
            target_count=0,
            books_dir=tmp_path,
        )
