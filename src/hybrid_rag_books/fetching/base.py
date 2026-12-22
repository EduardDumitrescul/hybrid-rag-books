"""Source-agnostic contracts and manifest writer for book fetching."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol


class PopularityGroup(StrEnum):
    """Corpus split distinguishing well-known from obscure books."""

    FAMOUS = "famous"
    LITTLE_KNOWN = "little_known"


@dataclass(frozen=True)
class BookRecord:
    """Immutable manifest entry for a fetched public-domain book."""

    book_id: str
    title: str
    author: str
    popularity_group: PopularityGroup
    download_count: int
    word_count: int
    estimated_pages: int
    source_url: str
    sha256: str


class BookFetcher(Protocol):
    """Contract for pluggable public-domain book source fetchers."""

    def fetch_group(
        self,
        *,
        group: PopularityGroup,
        target_count: int,
        books_dir: Path,
    ) -> list[BookRecord]: ...


def write_corpus_manifest(records: Sequence[BookRecord], path: Path) -> None:
    """Persist fetched book records as sorted, deterministic JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: (r.popularity_group.value, int(r.book_id)))
    content = json.dumps([asdict(r) for r in ordered], indent=2, sort_keys=True, ensure_ascii=False)
    path.write_text(content + "\n", encoding="utf-8")
