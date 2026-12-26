"""Unit tests for abstention threshold calibration sweep."""

from __future__ import annotations

import pytest

from hybrid_rag_books.evaluation import sweep_abstention_threshold


def test_sweep_finds_clean_separating_midpoint() -> None:
    scores = [0.1, 0.2, 0.8, 0.9]
    gold = [True, True, False, False]

    result = sweep_abstention_threshold(scores, gold)

    assert result.threshold == pytest.approx(0.5)
    assert result.scores.precision == pytest.approx(1.0)
    assert result.scores.recall == pytest.approx(1.0)
    assert result.scores.f1 == pytest.approx(1.0)


def test_sweep_handles_overlapping_scores_with_explicit_candidates() -> None:
    scores = [0.1, 0.4, 0.3, 0.9]
    gold = [True, True, False, False]

    result = sweep_abstention_threshold(scores, gold, candidates=[0.2, 0.5, 0.8])

    assert result.threshold == pytest.approx(0.5)
    assert result.scores.precision == pytest.approx(2 / 3)
    assert result.scores.recall == pytest.approx(1.0)
    assert result.scores.f1 == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("scores", "gold", "candidates", "expected_error"),
    [
        ([], [], None, "must be non-empty"),
        ([0.1, 0.2], [True], None, "Length mismatch"),
        ([0.1, float("nan")], [True, False], None, "must all be finite"),
        ([0.1, 0.2], [True, False], [], "candidates must be non-empty"),
        ([0.1, 0.2], [True, False], [float("inf")], "candidates must all be finite"),
    ],
)
def test_sweep_rejects_invalid_inputs(
    scores: list[float],
    gold: list[bool],
    candidates: list[float] | None,
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        sweep_abstention_threshold(scores, gold, candidates=candidates)
