"""CLI entrypoint matching the IRTM 2026-2027 project runtime contract."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

SYSTEM_CHOICES = ("ir", "llm", "rag")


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

    questions_parser = subparsers.add_parser("questions", help="Run Task 1 question answering.")
    questions_parser.add_argument("--input", type=Path, required=True, help="Questions JSON file.")
    questions_parser.add_argument("--output", type=Path, required=True, help="Answers JSON file.")
    questions_parser.add_argument(
        "--system",
        choices=SYSTEM_CHOICES,
        default=None,
        help="Run a single system (default: all three).",
    )

    chapter_parser = subparsers.add_parser("chapter", help="Run Task 2 chapter generation.")
    chapter_parser.add_argument("--input", type=Path, required=True, help="Outline JSON file.")
    chapter_parser.add_argument("--output", type=Path, required=True, help="Chapter JSON file.")
    chapter_parser.add_argument(
        "--system",
        choices=SYSTEM_CHOICES,
        default=None,
        help="Run a single system (default: all three).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the requested command."""
    args = build_parser().parse_args(argv)
    # TODO: Wire each command as its vertical slice lands.
    raise NotImplementedError(f"Command '{args.command}' is not yet implemented.")
