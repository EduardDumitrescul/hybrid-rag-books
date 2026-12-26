"""CLI entrypoint matching the IRTM 2026-2027 project runtime contract."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from hybrid_rag_books.generation.base import LLMClient
from hybrid_rag_books.indexing.base import Embedder
from hybrid_rag_books.pipeline import build_systems, run_chapter, run_index, run_questions
from hybrid_rag_books.retrieval.base import Reranker

SYSTEM_CHOICES = ("ir", "llm", "rag")
DEFAULT_INDEX_DIR = Path("index")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for index, questions, and chapter commands."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Hybrid RAG benchmark over public-domain books (IR, Zero-Shot LLM, RAG).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Build sparse and dense book indexes.")
    index_parser.add_argument("--books", type=Path, required=True, help="Directory of raw books.")
    index_parser.add_argument("--index", type=Path, required=True, help="Output index directory.")

    for name, help_text, in_help, out_help in (
        (
            "questions",
            "Run Task 1 question answering.",
            "Questions JSON file.",
            "Answers JSON file.",
        ),
        ("chapter", "Run Task 2 chapter generation.", "Outline JSON file.", "Chapter JSON file."),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("--input", type=Path, required=True, help=in_help)
        sub.add_argument("--output", type=Path, required=True, help=out_help)
        sub.add_argument("--index", type=Path, default=DEFAULT_INDEX_DIR, help="Index directory.")
        sub.add_argument("--system", choices=SYSTEM_CHOICES, default=None, help="Single system.")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    llm: LLMClient | None = None,
) -> int:
    """Parse CLI arguments and dispatch index, questions, or chapter workflows."""
    args = build_parser().parse_args(argv)
    if args.command == "index":
        run_index(args.books, args.index, embedder=embedder)
        return 0
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    selected = (args.system,) if args.system else SYSTEM_CHOICES
    systems = build_systems(selected, args.index, embedder=embedder, reranker=reranker, llm=llm)
    if args.command == "questions":
        run_questions(args.input, args.output, systems)
        return 0
    run_chapter(args.input, args.output, systems)
    return 0
