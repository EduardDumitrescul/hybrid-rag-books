"""Unit tests for shared JSONL chunk persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing.chunk_store import CHUNKS_FILENAME, load_chunks, save_chunks


def test_save_and_load_chunks_round_trip(tmp_path: Path) -> None:
    chunks = [
        Chunk("c1", "1", "CHAPTER I", "First passage.", 0, 14),
        Chunk("c2", "2", "CHAPTER II", "Second passage.", 5, 20),
    ]

    out_path = save_chunks(chunks, tmp_path / "index")
    assert out_path == tmp_path / "index" / CHUNKS_FILENAME
    assert load_chunks(tmp_path / "index") == chunks


def test_load_chunks_raises_for_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Chunks index file not found"):
        load_chunks(tmp_path / "missing")
