"""Unit tests for shared text-cleaning helpers."""

from __future__ import annotations

import pytest

from hybrid_rag_books.text_utils import strip_gutenberg_boilerplate


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Header\n*** START OF THE PROJECT GUTENBERG EBOOK A ***\n"
            "Body\n*** END OF THE PROJECT GUTENBERG EBOOK A ***\nFooter",
            "Body",
        ),
        (
            "Header\n*** START OF THIS PROJECT GUTENBERG EBOOK B ***\n"
            "Body\n*** END OF THIS PROJECT GUTENBERG EBOOK B ***\nFooter",
            "Body",
        ),
        ("Plain body without markers.", "Plain body without markers."),
    ],
)
def test_strip_gutenberg_boilerplate(raw: str, expected: str) -> None:
    assert strip_gutenberg_boilerplate(raw) == expected
