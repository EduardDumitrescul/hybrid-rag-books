"""Shared text-cleaning helpers used by fetching and reading modules."""

from __future__ import annotations

import re

_START_MARKER = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
_END_MARKER = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)


def strip_gutenberg_boilerplate(text: str) -> str:
    """Strip standard Project Gutenberg start/end boilerplate markers."""
    start = _START_MARKER.search(text)
    if start:
        text = text[start.end() :]
    end = _END_MARKER.search(text)
    if end:
        text = text[: end.start()]
    return text.strip()
