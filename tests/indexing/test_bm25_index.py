"""Deterministic unit tests for BM25Index."""

from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing import BM25Index


def _make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        book_id="1",
        chapter="CHAPTER I",
        text=text,
        start_char=0,
        end_char=len(text),
    )


def test_search_ranks_matching_chunks_first_and_caps_top_k() -> None:
    index = BM25Index(
        [
            _make_chunk("c1", "the white whale swam across the ocean"),
            _make_chunk("c2", "elizabeth walked to pemberley estate"),
            _make_chunk("c3", "captain ahab chased the great white whale"),
        ]
    )

    hits = index.search("white whale", top_k=2)

    assert [h.rank for h in hits] == [1, 2]
    assert {h.chunk.chunk_id for h in hits} == {"c1", "c3"}
    assert hits[0].score >= hits[1].score


def test_search_omits_zero_score_non_matches_and_handles_large_top_k() -> None:
    index = BM25Index(
        [
            _make_chunk("c1", "alpha beta gamma"),
            _make_chunk("c2", "delta epsilon zeta"),
            _make_chunk("c3", "eta theta iota"),
        ]
    )

    assert index.search("nonexistent", top_k=10) == []
    hits = index.search("ALPHA", top_k=10)
    assert [h.chunk.chunk_id for h in hits] == ["c1"]


def test_search_returns_empty_list_for_blank_query() -> None:
    index = BM25Index([_make_chunk("c1", "hello world")])

    assert index.search("   !!!  ", top_k=3) == []


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    original = BM25Index(
        [
            _make_chunk("c1", "frankenstein created a monster in ingolstadt"),
            _make_chunk("c2", "sherlock holmes lived at baker street"),
            _make_chunk("c3", "captain ahab sailed the stormy southern ocean"),
        ]
    )

    original.save(tmp_path / "index")
    reloaded = BM25Index.load(tmp_path / "index")
    hits = reloaded.search("sherlock baker street", top_k=1)

    assert hits[0].chunk.chunk_id == "c2"
    assert hits[0].rank == 1


def test_init_rejects_empty_chunks() -> None:
    with pytest.raises(ValueError, match="empty chunks"):
        BM25Index([])


@pytest.mark.parametrize("top_k", [0, -1])
def test_search_rejects_non_positive_top_k(top_k: int) -> None:
    index = BM25Index([_make_chunk("c1", "hello world")])

    with pytest.raises(ValueError, match="top_k must be positive"):
        index.search("hello", top_k=top_k)


def test_load_raises_for_missing_index_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Chunks index file not found"):
        BM25Index.load(tmp_path / "missing")
