"""Deterministic unit tests for DenseIndex using a fake Embedder."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing import DenseIndex


class _KeywordFakeEmbedder:
    """Maps simple keyword presence to deterministic 3D vectors."""

    def __init__(self, dim: int = 3) -> None:
        self._dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for text in texts:
            low = text.lower()
            vec = [
                float("whale" in low),
                float("sherlock" in low),
                float("frankenstein" in low),
            ]
            if self._dim != 3:
                vec = [1.0] * self._dim
            rows.append(vec)
        return np.array(rows, dtype=np.float32)


def _make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        book_id="1",
        chapter="CHAPTER I",
        text=text,
        start_char=0,
        end_char=len(text),
    )


def test_search_ranks_by_exact_cosine_similarity() -> None:
    embedder = _KeywordFakeEmbedder()
    index = DenseIndex.from_chunks(
        [
            _make_chunk("c1", "white whale ocean"),
            _make_chunk("c2", "sherlock baker street"),
            _make_chunk("c3", "frankenstein monster"),
        ],
        embedder,
    )

    hits = index.search("sherlock", embedder, top_k=2)

    assert [h.rank for h in hits] == [1, 2]
    assert hits[0].chunk.chunk_id == "c2"
    assert hits[0].score == pytest.approx(1.0)


def test_search_returns_empty_list_for_blank_query() -> None:
    embedder = _KeywordFakeEmbedder()
    index = DenseIndex.from_chunks([_make_chunk("c1", "whale")], embedder)

    assert index.search("   ", embedder, top_k=3) == []


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    embedder = _KeywordFakeEmbedder()
    original = DenseIndex.from_chunks(
        [
            _make_chunk("c1", "whale"),
            _make_chunk("c2", "frankenstein"),
        ],
        embedder,
    )

    original.save(tmp_path / "index")
    reloaded = DenseIndex.load(tmp_path / "index")
    hits = reloaded.search("frankenstein", embedder, top_k=1)

    assert hits[0].chunk.chunk_id == "c2"
    assert hits[0].score == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("vectors", "expected_error"),
    [
        (np.ones((2, 3), dtype=np.float32), "does not match chunks"),
        (np.zeros((1, 3), dtype=np.float32), "zero-norm"),
        (np.array([[np.nan, 1.0, 0.0]], dtype=np.float32), "non-finite"),
        (np.array([[np.inf, 1.0, 0.0]], dtype=np.float32), "non-finite"),
        (np.array([1.0, 0.0, 0.0], dtype=np.float32), "2D embedding matrix"),
    ],
)
def test_init_rejects_invalid_vectors(vectors: np.ndarray, expected_error: str) -> None:
    with pytest.raises(ValueError, match=expected_error):
        DenseIndex([_make_chunk("c1", "whale")], vectors)


def test_search_rejects_multiple_query_rows() -> None:
    class _TwoRowEmbedder:
        def embed(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((2, 3), dtype=np.float32)

    index = DenseIndex([_make_chunk("c1", "whale")], np.ones((1, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected 1 query vector"):
        index.search("whale", _TwoRowEmbedder(), top_k=1)


def test_search_rejects_dim_mismatch_and_non_positive_top_k() -> None:
    index = DenseIndex.from_chunks([_make_chunk("c1", "whale")], _KeywordFakeEmbedder(dim=3))

    with pytest.raises(ValueError, match="top_k must be positive"):
        index.search("whale", _KeywordFakeEmbedder(dim=3), top_k=0)
    with pytest.raises(ValueError, match="does not match index dim"):
        index.search("whale", _KeywordFakeEmbedder(dim=4), top_k=1)


def test_load_raises_for_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Dense vectors file not found"):
        DenseIndex.load(tmp_path)
    np.save(tmp_path / "dense_vectors.npy", np.ones((1, 3), dtype=np.float32))
    with pytest.raises(FileNotFoundError, match="Dense chunks file not found"):
        DenseIndex.load(tmp_path)
