"""Deterministic unit tests for end-to-end pipeline orchestration."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from hybrid_rag_books.generation.base import GenerationRequest
from hybrid_rag_books.indexing.base import SearchHit
from hybrid_rag_books.pipeline import build_systems, run_chapter, run_index, run_questions


class _FakeReranker:
    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        del query
        return [
            SearchHit(chunk=h.chunk, score=0.9, rank=rank)
            for rank, h in enumerate(hits[:top_k], start=1)
        ]


class _FakeEmbedder:
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([[1.0, 0.2] for _ in texts], dtype=np.float32)


class _FakeLLM:
    model_id = "fake/llm"

    def generate(self, request: GenerationRequest) -> str:
        return "Stubbed output."


def test_run_index_rejects_missing_or_empty_books_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Books directory not found"):
        run_index(tmp_path / "missing", tmp_path / "index")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No .txt books found"):
        run_index(empty_dir, tmp_path / "index")


def test_run_index_saves_sparse_and_dense_indexes(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    (books_dir / "84.txt").write_text(
        "CHAPTER I\n\nVictor studied in Ingolstadt.", encoding="utf-8"
    )
    index_dir = tmp_path / "index"

    count = run_index(books_dir, index_dir, embedder=_FakeEmbedder())

    assert count == 1
    assert (index_dir / "chunks.jsonl").exists()
    assert (index_dir / "dense_vectors.npy").exists()


def test_run_questions_and_chapter_validate_json_shapes(tmp_path: Path) -> None:
    bad_questions = tmp_path / "bad_q.json"
    bad_questions.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON list of objects"):
        run_questions(bad_questions, tmp_path / "out_q.json", {})

    bad_outline = tmp_path / "bad_o.json"
    bad_outline.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object with 'title' and 'outline'"):
        run_chapter(bad_outline, tmp_path / "out_o.json", {})


def test_build_systems_constructs_single_system_without_unused_backend(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    (books_dir / "84.txt").write_text(
        "CHAPTER I\n\nVictor studied in Ingolstadt.", encoding="utf-8"
    )
    index_dir = tmp_path / "index"
    run_index(books_dir, index_dir, embedder=_FakeEmbedder())

    ir_only = build_systems(["ir"], index_dir, embedder=_FakeEmbedder())
    assert list(ir_only.keys()) == ["ir"]

    llm_only = build_systems(["llm"], index_dir, llm=_FakeLLM())
    assert list(llm_only.keys()) == ["llm"]


def test_build_systems_wires_lazy_default_backends_without_gpu(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    (books_dir / "84.txt").write_text(
        "CHAPTER I\n\nVictor studied in Ingolstadt.", encoding="utf-8"
    )
    index_dir = tmp_path / "index"
    run_index(books_dir, index_dir, embedder=_FakeEmbedder())

    built = build_systems(["ir", "llm", "rag"], index_dir)

    assert list(built.keys()) == ["ir", "llm", "rag"]


def test_run_chapter_balances_dual_book_retrieval_when_books_present(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    (books_dir / "120.txt").write_text("CHAPTER I\n\nTreasure island voyage.", encoding="utf-8")
    (books_dir / "40010.txt").write_text("CHAPTER I\n\nSouth seas island voyage.", encoding="utf-8")
    (books_dir / "999.txt").write_text("CHAPTER I\n\nVoyage voyage voyage.", encoding="utf-8")
    index_dir = tmp_path / "index"
    run_index(books_dir, index_dir, embedder=_FakeEmbedder())

    outline = tmp_path / "outline.json"
    outline.write_text(
        json.dumps({"title": "Sea", "books": ["120", "40010"], "outline": ["island voyage"]}),
        encoding="utf-8",
    )
    out_file = tmp_path / "chapter.json"
    systems = build_systems(
        ["ir", "rag"],
        index_dir,
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        llm=_FakeLLM(),
    )

    run_chapter(outline, out_file, systems)

    data = json.loads(out_file.read_text(encoding="utf-8"))
    cited_books = {c["chunk"]["book_id"] for c in data["rag"]["citations_per_paragraph"][0]}
    assert cited_books == {"120", "40010"}


def test_run_chapter_keeps_cross_genre_book_below_qa_threshold(tmp_path: Path) -> None:
    class _CrossGenreReranker:
        def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
            del query
            scored = [
                SearchHit(
                    chunk=h.chunk,
                    score=0.9 if h.chunk.book_id == "244" else 0.2,
                    rank=rank,
                )
                for rank, h in enumerate(hits[:top_k], start=1)
            ]
            return scored

    books_dir = tmp_path / "books"
    books_dir.mkdir()
    (books_dir / "244.txt").write_text(
        "CHAPTER I\n\nSherlock Holmes in Baker Street.", encoding="utf-8"
    )
    (books_dir / "39993.txt").write_text(
        "CHAPTER I\n\nPeonies and irises in garden soil.", encoding="utf-8"
    )
    index_dir = tmp_path / "index"
    run_index(books_dir, index_dir, embedder=_FakeEmbedder())

    outline = tmp_path / "outline.json"
    outline.write_text(
        json.dumps(
            {
                "title": "Soil of Baker Street",
                "books": ["244", "39993"],
                "outline": ["Sherlock Holmes inspects garden soil and peonies"],
            }
        ),
        encoding="utf-8",
    )
    out_file = tmp_path / "chapter.json"
    systems = build_systems(
        ["ir", "rag"],
        index_dir,
        embedder=_FakeEmbedder(),
        reranker=_CrossGenreReranker(),
        llm=_FakeLLM(),
    )

    run_chapter(outline, out_file, systems)

    data = json.loads(out_file.read_text(encoding="utf-8"))
    rag_books = {c["chunk"]["book_id"] for c in data["rag"]["citations_per_paragraph"][0]}
    assert rag_books == {"244", "39993"}
    ir_book = data["ir"]["citations_per_paragraph"][0][0]["chunk"]["book_id"]
    assert ir_book in {"244", "39993"}
    # Original Task 1 retriever still enforces the QA abstention threshold.
    assert systems["ir"].answer_question("peonies in garden soil").abstained is False
    assert {c.chunk.book_id for c in systems["ir"].answer_question("peonies").citations} == {"244"}
