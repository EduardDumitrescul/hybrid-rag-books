"""Unit tests for shared fetching constants, validation, HTTP, and Gutenberg helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from hybrid_rag_books.fetching.base import PopularityGroup
from hybrid_rag_books.fetching.common import (
    count_body_words,
    is_excluded_title,
    is_valid_book_id,
    matches_popularity_group,
    save_book,
    strip_gutenberg_boilerplate,
    urllib_get,
    validate_fetch_args,
)


@pytest.mark.parametrize(
    ("url", "expected_error"),
    [
        ("file:///etc/passwd", "Unsupported URL scheme"),
        ("ftp://example.org/book.txt", "Unsupported URL scheme"),
        ("not-a-url", "Unsupported URL scheme"),
    ],
)
def test_urllib_get_rejects_non_http_schemes(url: str, expected_error: str) -> None:
    with pytest.raises(ValueError, match=expected_error):
        urllib_get(url)


def test_urllib_get_rejects_non_positive_timeout() -> None:
    with pytest.raises(ValueError, match="timeout must be positive"):
        urllib_get("https://example.org/book.txt", timeout=0)


@pytest.mark.parametrize(
    ("group", "target_count", "expected_error"),
    [
        ("unknown", 1, "Unsupported popularity group"),
        (PopularityGroup.FAMOUS, 0, "target_count must be positive"),
        (PopularityGroup.LITTLE_KNOWN, -1, "target_count must be positive"),
    ],
)
def test_validate_fetch_args_rejects_invalid_inputs(
    group: PopularityGroup,
    target_count: int,
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        validate_fetch_args(group, target_count)


@pytest.mark.parametrize(
    ("book_id", "expected"),
    [("1", True), ("42", True), ("0", False), ("-5", False), ("../evil", False), ("", False)],
)
def test_is_valid_book_id(book_id: str, expected: bool) -> None:
    assert is_valid_book_id(book_id) is expected


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Pride and Prejudice", False),
        ("", True),
        ("A Complete Dictionary", True),
        ("Poetry Anthology", True),
    ],
)
def test_is_excluded_title(title: str, expected: bool) -> None:
    assert is_excluded_title(title) is expected


@pytest.mark.parametrize(
    ("downloads", "group", "expected"),
    [
        (20_000, PopularityGroup.FAMOUS, True),
        (19_999, PopularityGroup.FAMOUS, False),
        (500, PopularityGroup.LITTLE_KNOWN, True),
        (501, PopularityGroup.LITTLE_KNOWN, False),
    ],
)
def test_matches_popularity_group(downloads: int, group: PopularityGroup, expected: bool) -> None:
    assert matches_popularity_group(downloads, group) is expected


def test_strip_gutenberg_boilerplate_and_count_body_words() -> None:
    raw = (
        "Header\n"
        "*** START OF THIS PROJECT GUTENBERG EBOOK DEMO ***\n"
        "one two three four\n"
        "*** END OF THIS PROJECT GUTENBERG EBOOK DEMO ***\n"
        "Footer"
    )
    assert strip_gutenberg_boilerplate(raw) == "one two three four"
    assert count_body_words(raw.encode()) == 4


def test_save_book_writes_raw_bytes_and_returns_record(tmp_path: Path) -> None:
    raw = b"raw book content"

    record = save_book(
        book_id="99",
        title="Sample",
        author="Author",
        group=PopularityGroup.FAMOUS,
        downloads=20_000,
        source_url="https://example.org/99.txt",
        raw_bytes=raw,
        word_count=30_000,
        books_dir=tmp_path,
    )

    assert (tmp_path / "99.txt").read_bytes() == raw
    assert record.book_id == "99"
    assert record.estimated_pages == 100
    assert record.sha256 == hashlib.sha256(raw).hexdigest()
