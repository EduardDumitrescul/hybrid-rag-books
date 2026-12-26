"""End-to-end test for scripts/run_experiments.py using deterministic local fakes."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from hybrid_rag_books.generation.base import GenerationRequest
from hybrid_rag_books.indexing.base import SearchHit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_experiments  # noqa: E402


class _FakeEmbedder:
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.array(
            [[float("holmes" in t.lower()) + 0.1, float("sea" in t.lower()) + 0.1] for t in texts],
            dtype=np.float32,
        )


class _FakeReranker:
    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        del query
        return [
            SearchHit(chunk=h.chunk, score=0.9 if "holmes" in h.chunk.text.lower() else 0.1, rank=i)
            for i, h in enumerate(hits[:top_k], start=1)
        ]


class _FakeLLM:
    model_id = "fake/qwen3-4b"

    def generate(self, request: GenerationRequest) -> str:
        del request
        return "Stubbed reply."


def test_run_pipeline_executes_all_stages_end_to_end(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    (books_dir / "1661.txt").write_text(
        "CHAPTER I\n\nSherlock Holmes lived on Baker Street.", encoding="utf-8"
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([{"book_id": "1661", "source_url": "https://example.invalid", "sha256": "0"}]),
        encoding="utf-8",
    )
    dev_q = tmp_path / "dev.json"
    dev_q.write_text(
        json.dumps(
            [
                {
                    "id": "d1",
                    "kind": "answerable",
                    "target_book": "1661",
                    "target_chunk": "1661:1:0",
                    "question": "Where did Holmes live?",
                },
                {
                    "id": "d2",
                    "kind": "general_unrelated",
                    "target_book": None,
                    "target_chunk": None,
                    "question": "What is the boiling point of water?",
                },
            ]
        ),
        encoding="utf-8",
    )
    test_q = tmp_path / "test.json"
    test_q.write_text(json.dumps([{"question": "Where did Holmes live?"}]), encoding="utf-8")
    outline = tmp_path / "outline.json"
    outline.write_text(
        json.dumps({"title": "Chapter", "books": ["1661"], "outline": ["Holmes in London."]}),
        encoding="utf-8",
    )
    output_dir = tmp_path / "out"

    summary = run_experiments.run_pipeline(
        manifest_path=manifest,
        books_dir=books_dir,
        index_dir=tmp_path / "index",
        dev_questions_path=dev_q,
        test_questions_path=test_q,
        outline_path=outline,
        output_dir=output_dir,
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        llm=_FakeLLM(),
    )

    assert summary["experiment"] == "exp03_hybrid_reranker_dev"
    assert summary["book_hit_at_3"] == 1.0
    assert (output_dir / "exp03_summary.json").exists()
    assert set(json.loads((output_dir / "answers.json").read_text(encoding="utf-8"))) == {
        "ir",
        "llm",
        "rag",
    }
    assert set(json.loads((output_dir / "chapter.json").read_text(encoding="utf-8"))) == {
        "ir",
        "llm",
        "rag",
    }


def test_ensure_books_rejects_non_http_url_scheme(tmp_path: Path) -> None:
    import pytest

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([{"book_id": "1", "source_url": "file:///etc/passwd", "sha256": "0"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported source_url scheme"):
        run_experiments.ensure_books(manifest, tmp_path / "books")


def test_run_exp03_rejects_dev_set_without_answerable_items(tmp_path: Path) -> None:
    import pytest

    books_dir = tmp_path / "books"
    books_dir.mkdir()
    (books_dir / "1661.txt").write_text("CHAPTER I\n\nSherlock Holmes.", encoding="utf-8")
    index_dir = tmp_path / "index"
    run_experiments.cli_main(
        ["index", "--books", str(books_dir), "--index", str(index_dir)],
        embedder=_FakeEmbedder(),
    )
    dev_q = tmp_path / "dev.json"
    dev_q.write_text(
        json.dumps([{"id": "d1", "kind": "general_unrelated", "question": "What is gold?"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least one answerable question"):
        run_experiments.run_exp03(
            index_dir,
            dev_q,
            tmp_path / "out",
            embedder=_FakeEmbedder(),
            reranker=_FakeReranker(),
        )


def test_run_pipeline_rebuilds_when_chunks_jsonl_missing(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    (books_dir / "1661.txt").write_text(
        "CHAPTER I\n\nSherlock Holmes lived on Baker Street.", encoding="utf-8"
    )
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    np.save(index_dir / "dense_vectors.npy", np.array([[1.0, 0.0]], dtype=np.float32))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([{"book_id": "1661", "source_url": "https://example.invalid", "sha256": "0"}]),
        encoding="utf-8",
    )
    dev_q = tmp_path / "dev.json"
    dev_q.write_text(
        json.dumps(
            [
                {
                    "id": "d1",
                    "kind": "answerable",
                    "target_book": "1661",
                    "target_chunk": "1661:1:0",
                    "question": "Where did Holmes live?",
                }
            ]
        ),
        encoding="utf-8",
    )
    test_q = tmp_path / "test.json"
    test_q.write_text(json.dumps([{"question": "Where did Holmes live?"}]), encoding="utf-8")
    outline = tmp_path / "outline.json"
    outline.write_text(
        json.dumps({"title": "Chapter", "books": ["1661"], "outline": ["Holmes."]}),
        encoding="utf-8",
    )

    run_experiments.run_pipeline(
        manifest_path=manifest,
        books_dir=books_dir,
        index_dir=index_dir,
        dev_questions_path=dev_q,
        test_questions_path=test_q,
        outline_path=outline,
        output_dir=tmp_path / "out",
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        llm=_FakeLLM(),
    )

    assert (index_dir / "chunks.jsonl").exists()
