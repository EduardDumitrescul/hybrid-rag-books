"""Deterministic unit tests for the Gutendex API book fetcher."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from hybrid_rag_books.fetching import GutendexFetcher, PopularityGroup
from hybrid_rag_books.fetching.gutendex_fetcher import _select_text_format


def _make_book_item(
    *,
    book_id: Any = 1,
    title: str = "Sample Novel",
    authors: list[dict[str, str]] | None = None,
    downloads: Any = 30_000,
    formats: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "id": book_id,
        "title": title,
        "authors": [{"name": "Jane Doe"}] if authors is None else authors,
        "download_count": downloads,
        "formats": formats
        if formats is not None
        else {"text/plain; charset=utf-8": f"https://example.org/{book_id}.txt"},
    }


def _make_gutenberg_text(word_count: int) -> bytes:
    body = " ".join(["word"] * word_count)
    text = (
        "*** START OF THE PROJECT GUTENBERG EBOOK SAMPLE ***\n"
        f"{body}\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK SAMPLE ***\n"
        "License boilerplate " * 50
    )
    return text.encode("utf-8")


@pytest.mark.parametrize(
    ("formats", "expected_url"),
    [
        (
            {
                "text/plain; charset=us-ascii": "https://example.org/ascii.txt",
                "text/plain; charset=utf-8": "https://example.org/utf8.txt",
            },
            "https://example.org/utf8.txt",
        ),
        (
            {"text/plain; charset=us-ascii": "https://example.org/ascii.txt"},
            "https://example.org/ascii.txt",
        ),
        ({"text/plain": "https://example.org/plain.txt"}, "https://example.org/plain.txt"),
        ({"text/plain; charset=utf-8": "https://example.org/book.ZIP?dl=1"}, None),
        ({"application/epub+zip": "https://example.org/book.epub"}, None),
    ],
)
def test_select_text_format_prefers_utf8_and_skips_zips(
    formats: dict[str, str],
    expected_url: str | None,
) -> None:
    assert _select_text_format(formats)[0] == expected_url


def test_fetch_group_saves_matching_book_and_computes_metadata(tmp_path: Path) -> None:
    raw_book = _make_gutenberg_text(35_000)
    page_1 = json.dumps({"results": [_make_book_item(book_id=42)], "next": None}).encode("utf-8")
    responses = {
        "https://gutendex.com/books/?languages=en&copyright=false&sort=popular": page_1,
        "https://example.org/42.txt": raw_book,
    }
    fetcher = GutendexFetcher(http_get=lambda url: responses[url])

    records = fetcher.fetch_group(
        group=PopularityGroup.FAMOUS,
        target_count=1,
        books_dir=tmp_path / "books",
    )

    assert len(records) == 1
    record = records[0]
    assert record.book_id == "42"
    assert record.popularity_group is PopularityGroup.FAMOUS
    assert record.word_count == 35_000
    assert record.estimated_pages == 117
    assert record.sha256 == hashlib.sha256(raw_book).hexdigest()
    assert (tmp_path / "books" / "42.txt").read_bytes() == raw_book


@pytest.mark.parametrize(
    ("group", "downloads", "word_count"),
    [
        (PopularityGroup.FAMOUS, 20_000, 30_000),
        (PopularityGroup.FAMOUS, 20_000, 120_000),
        (PopularityGroup.LITTLE_KNOWN, 500, 30_000),
        (PopularityGroup.LITTLE_KNOWN, 0, 50_000),
    ],
)
def test_fetch_group_accepts_inclusive_boundaries(
    tmp_path: Path,
    group: PopularityGroup,
    downloads: int,
    word_count: int,
) -> None:
    page = json.dumps(
        {"results": [_make_book_item(book_id=7, downloads=downloads)], "next": None}
    ).encode("utf-8")
    responses = {
        "https://api.test/page1": page,
        "https://example.org/7.txt": _make_gutenberg_text(word_count),
    }
    fetcher = GutendexFetcher(http_get=lambda url: responses[url])

    records = fetcher.fetch_group(
        group=group,
        target_count=1,
        books_dir=tmp_path / "books",
        start_url="https://api.test/page1",
    )

    assert len(records) == 1
    assert records[0].popularity_group is group


def test_fetch_group_defaults_missing_author_to_unknown(tmp_path: Path) -> None:
    page = json.dumps({"results": [_make_book_item(book_id=9, authors=[])], "next": None}).encode(
        "utf-8"
    )
    responses = {
        "https://api.test/page1": page,
        "https://example.org/9.txt": _make_gutenberg_text(35_000),
    }
    fetcher = GutendexFetcher(http_get=lambda url: responses[url])

    records = fetcher.fetch_group(
        group=PopularityGroup.FAMOUS,
        target_count=1,
        books_dir=tmp_path / "books",
        start_url="https://api.test/page1",
    )

    assert records[0].author == "Unknown"


@pytest.mark.parametrize(
    ("group", "item", "word_count"),
    [
        (PopularityGroup.FAMOUS, _make_book_item(book_id=1, downloads=19_999), 40_000),
        (PopularityGroup.LITTLE_KNOWN, _make_book_item(book_id=2, downloads=501), 40_000),
        (PopularityGroup.LITTLE_KNOWN, _make_book_item(book_id=3, downloads=None), 40_000),
        (PopularityGroup.LITTLE_KNOWN, _make_book_item(book_id=4, downloads=True), 40_000),
        (PopularityGroup.FAMOUS, _make_book_item(book_id=5, title="A Complete Dictionary"), 40_000),
        (PopularityGroup.FAMOUS, _make_book_item(book_id=6, downloads=30_000), 29_999),
        (PopularityGroup.FAMOUS, _make_book_item(book_id=7, downloads=30_000), 120_001),
        (PopularityGroup.FAMOUS, _make_book_item(book_id=8, formats={}), 40_000),
        (PopularityGroup.FAMOUS, _make_book_item(book_id="../evil"), 40_000),
        (PopularityGroup.FAMOUS, _make_book_item(book_id=None), 40_000),
    ],
)
def test_fetch_group_filters_ineligible_books(
    tmp_path: Path,
    group: PopularityGroup,
    item: dict[str, Any],
    word_count: int,
) -> None:
    page = json.dumps({"results": [item], "next": None}).encode("utf-8")
    raw_book = _make_gutenberg_text(word_count)
    responses = {
        "https://api.test/page1": page,
        f"https://example.org/{item['id']}.txt": raw_book,
    }
    fetcher = GutendexFetcher(http_get=lambda url: responses[url])

    records = fetcher.fetch_group(
        group=group,
        target_count=1,
        books_dir=tmp_path / "books",
        start_url="https://api.test/page1",
    )

    assert records == []


def test_fetch_group_deduplicates_ids_and_breaks_pagination_cycles(tmp_path: Path) -> None:
    raw_book = _make_gutenberg_text(40_000)
    page_1 = json.dumps(
        {
            "results": [
                _make_book_item(book_id=10, authors=[{"name": "Author A"}]),
                _make_book_item(book_id=10, authors=[{"name": "Author A"}]),
            ],
            "next": "https://api.test/page1",
        }
    ).encode("utf-8")
    responses = {"https://api.test/page1": page_1, "https://example.org/10.txt": raw_book}
    fetcher = GutendexFetcher(http_get=lambda url: responses[url])

    records = fetcher.fetch_group(
        group=PopularityGroup.FAMOUS,
        target_count=3,
        books_dir=tmp_path / "books",
        start_url="https://api.test/page1",
    )

    assert [r.book_id for r in records] == ["10"]


def test_fetch_group_enforces_author_cap_across_pages(tmp_path: Path) -> None:
    raw_book = _make_gutenberg_text(40_000)
    page_1 = json.dumps(
        {
            "results": [
                _make_book_item(book_id=1, authors=[{"name": "Same Author"}]),
                _make_book_item(book_id=2, authors=[{"name": "Same Author"}]),
                _make_book_item(book_id=3, authors=[{"name": "Same Author"}]),
            ],
            "next": "https://api.test/page2",
        }
    ).encode("utf-8")
    page_2 = json.dumps(
        {
            "results": [_make_book_item(book_id=4, authors=[{"name": "Other Author"}])],
            "next": None,
        }
    ).encode("utf-8")
    responses = {
        "https://api.test/page1": page_1,
        "https://api.test/page2": page_2,
        "https://example.org/1.txt": raw_book,
        "https://example.org/2.txt": raw_book,
        "https://example.org/3.txt": raw_book,
        "https://example.org/4.txt": raw_book,
    }
    fetcher = GutendexFetcher(http_get=lambda url: responses[url])

    records = fetcher.fetch_group(
        group=PopularityGroup.FAMOUS,
        target_count=3,
        books_dir=tmp_path / "books",
        start_url="https://api.test/page1",
    )

    assert [r.book_id for r in records] == ["1", "2", "4"]


@pytest.mark.parametrize("target_count", [0, -1])
def test_fetch_group_rejects_non_positive_target(tmp_path: Path, target_count: int) -> None:
    fetcher = GutendexFetcher(http_get=lambda _: b"")

    with pytest.raises(ValueError, match="target_count must be positive"):
        fetcher.fetch_group(
            group=PopularityGroup.FAMOUS,
            target_count=target_count,
            books_dir=tmp_path,
        )


def test_fetch_group_rejects_invalid_group(tmp_path: Path) -> None:
    fetcher = GutendexFetcher(http_get=lambda _: b"")

    with pytest.raises(ValueError, match="Unsupported popularity group"):
        fetcher.fetch_group(
            group="unknown",  # type: ignore[arg-type]
            target_count=1,
            books_dir=tmp_path,
        )
