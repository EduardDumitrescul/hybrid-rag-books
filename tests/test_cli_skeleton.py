"""Smoke tests for the CLI entrypoint."""

from __future__ import annotations

import pytest

from hybrid_rag_books.cli import build_parser, main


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


@pytest.mark.parametrize(
    ("argv", "expected_command"),
    [
        (["index", "--books", "books/", "--index", "index/"], "index"),
        (["questions", "--input", "q.json", "--output", "a.json"], "questions"),
        (["chapter", "--input", "o.json", "--output", "c.json"], "chapter"),
    ],
)
def test_main_raises_not_implemented_for_scaffolded_commands(
    argv: list[str],
    expected_command: str,
) -> None:
    with pytest.raises(NotImplementedError, match=expected_command):
        main(argv)
