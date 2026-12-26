"""End-to-end smoke tests for the CLI pipeline skeleton using fakes."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from hybrid_rag_books.cli import build_parser, main
from hybrid_rag_books.generation.base import GenerationRequest
from hybrid_rag_books.indexing.base import SearchHit


class _FakeReranker:
    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        del query
        return [
            SearchHit(chunk=h.chunk, score=0.9, rank=rank)
            for rank, h in enumerate(hits[:top_k], start=1)
        ]


class _FakeEmbedder:
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = [
            [float("holmes" in t.lower()) + 0.1, float("whale" in t.lower()) + 0.1] for t in texts
        ]
        return np.array(rows, dtype=np.float32)


class _FakeLLM:
    model_id = "fake/qwen3-4b"

    def generate(self, request: GenerationRequest) -> str:
        return "Stubbed answer."


@pytest.mark.parametrize(
    ("argv", "expected_command", "expected_system"),
    [
        (["index", "--books", "books/", "--index", "index/"], "index", None),
        (["questions", "--input", "q.json", "--output", "a.json"], "questions", None),
        (
            ["questions", "--input", "q.json", "--output", "a.json", "--system", "rag"],
            "questions",
            "rag",
        ),
        (["chapter", "--input", "o.json", "--output", "c.json", "--system", "ir"], "chapter", "ir"),
        (
            ["chapter", "--input", "o.json", "--output", "c.json", "--system", "llm"],
            "chapter",
            "llm",
        ),
    ],
)
def test_build_parser_accepts_required_cli_contract(
    argv: list[str],
    expected_command: str,
    expected_system: str | None,
) -> None:
    args = build_parser().parse_args(argv)

    assert args.command == expected_command
    assert getattr(args, "system", None) == expected_system


def test_main_runs_full_index_questions_and_chapter_pipeline(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    (books_dir / "1661.txt").write_text(
        "CHAPTER I\n\nSherlock Holmes lived at Baker Street.", encoding="utf-8"
    )
    index_dir = tmp_path / "index"
    questions_file = tmp_path / "questions.json"
    questions_file.write_text(
        json.dumps([{"question": "Who lived at Baker Street?"}]), encoding="utf-8"
    )
    answers_file = tmp_path / "answers.json"
    outline_file = tmp_path / "outline.json"
    outline_file.write_text(
        json.dumps({"title": "A Case", "outline": ["Holmes arrives."]}), encoding="utf-8"
    )
    chapter_file = tmp_path / "chapter.json"

    embedder = _FakeEmbedder()
    reranker = _FakeReranker()
    llm = _FakeLLM()

    assert (
        main(["index", "--books", str(books_dir), "--index", str(index_dir)], embedder=embedder)
        == 0
    )
    assert (index_dir / "chunks.jsonl").exists()
    assert (index_dir / "dense_vectors.npy").exists()

    assert (
        main(
            [
                "questions",
                "--input",
                str(questions_file),
                "--output",
                str(answers_file),
                "--index",
                str(index_dir),
            ],
            embedder=embedder,
            reranker=reranker,
            llm=llm,
        )
        == 0
    )
    answers = json.loads(answers_file.read_text(encoding="utf-8"))
    assert set(answers.keys()) == {"ir", "llm", "rag"}
    assert answers["llm"][0]["answer"] == "Stubbed answer."
    assert answers["rag"][0]["citations"][0]["chunk"]["book_id"] == "1661"

    assert (
        main(
            [
                "chapter",
                "--input",
                str(outline_file),
                "--output",
                str(chapter_file),
                "--index",
                str(index_dir),
            ],
            embedder=embedder,
            reranker=reranker,
            llm=llm,
        )
        == 0
    )
    chapters = json.loads(chapter_file.read_text(encoding="utf-8"))
    assert set(chapters.keys()) == {"ir", "llm", "rag"}
    assert chapters["rag"]["paragraphs"] == ["Stubbed answer."]


def test_main_raises_file_not_found_when_index_missing(tmp_path: Path) -> None:
    q = tmp_path / "q.json"
    q.write_text("[]", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Chunks index file not found"):
        main(
            [
                "questions",
                "--input",
                str(q),
                "--output",
                str(tmp_path / "a.json"),
                "--index",
                str(tmp_path / "missing_index"),
                "--system",
                "ir",
            ]
        )


def test_main_fails_fast_for_missing_input_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Input file not found"):
        main(
            [
                "questions",
                "--input",
                str(tmp_path / "missing.json"),
                "--output",
                str(tmp_path / "a.json"),
            ]
        )
