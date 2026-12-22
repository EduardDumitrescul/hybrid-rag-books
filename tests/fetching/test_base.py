"""Unit tests for source-agnostic fetching contracts and manifest serialization."""

from __future__ import annotations

import json
from pathlib import Path

from hybrid_rag_books.fetching.base import BookRecord, PopularityGroup, write_corpus_manifest


def test_write_corpus_manifest_sorts_records_deterministically(tmp_path: Path) -> None:
    records = [
        BookRecord(
            "10", "B", "A", PopularityGroup.FAMOUS, 20_000, 35_000, 117, "https://e/10", "h1"
        ),
        BookRecord(
            "2", "C", "A", PopularityGroup.FAMOUS, 18_000, 35_000, 117, "https://e/2", "h2"
        ),
        BookRecord(
            "1", "A", "A", PopularityGroup.LITTLE_KNOWN, 10, 35_000, 117, "https://e/1", "h3"
        ),
    ]
    manifest_path = tmp_path / "data" / "manifest.json"

    write_corpus_manifest(records, manifest_path)

    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert [(r["popularity_group"], r["book_id"]) for r in loaded] == [
        ("famous", "2"),
        ("famous", "10"),
        ("little_known", "1"),
    ]
