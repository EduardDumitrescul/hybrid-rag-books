"""Deterministic unit tests for retrieval and abstention metrics."""

from __future__ import annotations

import pytest

from hybrid_rag_books.evaluation import AbstentionScores, abstention_f1, hit_at_k, mrr_at_k


@pytest.mark.parametrize(
    ("ranked", "relevant", "k", "expected"),
    [
        (["a", "b", "c"], frozenset({"b"}), 3, 1.0),
        (["a", "b", "c"], frozenset({"c"}), 2, 0.0),
        (["a", "b", "c"], frozenset({"z"}), 3, 0.0),
        ([], frozenset({"a"}), 3, 0.0),
    ],
)
def test_hit_at_k(ranked: list[str], relevant: frozenset[str], k: int, expected: float) -> None:
    assert hit_at_k(ranked, relevant, k=k) == expected


@pytest.mark.parametrize(
    ("ranked", "relevant", "k", "expected"),
    [
        (["a", "b", "c"], frozenset({"a"}), 3, 1.0),
        (["a", "b", "c"], frozenset({"b"}), 3, 0.5),
        (["a", "b", "c"], frozenset({"c"}), 2, 0.0),
        (["a", "b", "c"], frozenset({"b", "c"}), 3, 0.5),
        ([], frozenset({"a"}), 10, 0.0),
    ],
)
def test_mrr_at_k(ranked: list[str], relevant: frozenset[str], k: int, expected: float) -> None:
    assert mrr_at_k(ranked, relevant, k=k) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("gold", "pred", "expected"),
    [
        ([True, True, False, False], [True, False, True, False], AbstentionScores(0.5, 0.5, 0.5)),
        ([True, False], [True, False], AbstentionScores(1.0, 1.0, 1.0)),
        ([False, False], [False, False], AbstentionScores(0.0, 0.0, 0.0)),
        ([True, True], [False, False], AbstentionScores(0.0, 0.0, 0.0)),
    ],
)
def test_abstention_f1(
    gold: list[bool],
    pred: list[bool],
    expected: AbstentionScores,
) -> None:
    assert abstention_f1(gold, pred) == expected


def test_metrics_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        hit_at_k(["a"], frozenset({"a"}), k=0)
    with pytest.raises(ValueError, match="relevant_ids must be non-empty"):
        mrr_at_k(["a"], frozenset(), k=3)
    with pytest.raises(ValueError, match="Inputs must be non-empty"):
        abstention_f1([], [])
    with pytest.raises(ValueError, match="Length mismatch"):
        abstention_f1([True], [True, False])
