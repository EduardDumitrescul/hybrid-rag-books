"""Dev-set abstention threshold sweep maximizing binary abstention F1."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from hybrid_rag_books.evaluation.metrics import AbstentionScores, abstention_f1

_BOUNDARY_EPS = 1e-6


@dataclass(frozen=True)
class CalibrationResult:
    """Best abstention threshold τ and its abstention metrics on a dev set."""

    threshold: float
    scores: AbstentionScores


def sweep_abstention_threshold(
    top_scores: Sequence[float],
    gold_should_abstain: Sequence[bool],
    *,
    candidates: Sequence[float] | None = None,
) -> CalibrationResult:
    """Find threshold τ maximizing abstention_f1 under rule `score < τ => abstain`."""
    if not top_scores:
        raise ValueError("Inputs must be non-empty.")
    if len(top_scores) != len(gold_should_abstain):
        raise ValueError(
            f"Length mismatch: scores={len(top_scores)}, gold={len(gold_should_abstain)}"
        )
    if not all(math.isfinite(s) for s in top_scores):
        raise ValueError("top_scores must all be finite.")

    grid = _resolve_candidates(top_scores, candidates)
    if not grid:
        raise ValueError("candidates must be non-empty.")

    best: CalibrationResult | None = None
    best_key: tuple[float, float, float] | None = None
    for tau in grid:
        preds = [score < tau for score in top_scores]
        scores = abstention_f1(gold_should_abstain, preds)
        # Maximize F1, then precision, then prefer lower threshold on exact ties.
        key = (scores.f1, scores.precision, -tau)
        if best_key is None or key > best_key:
            best_key = key
            best = CalibrationResult(threshold=tau, scores=scores)

    assert best is not None
    return best


def _resolve_candidates(
    top_scores: Sequence[float],
    candidates: Sequence[float] | None,
) -> list[float]:
    """Return sorted candidate thresholds covering every distinct score split.

    When explicit candidates are omitted, evaluates midpoints between adjacent unique
    scores plus sentinel margins below the min and above the max so "abstain on none"
    and "abstain on all" remain reachable under the strict `score < tau` rule.
    """
    if candidates is not None:
        if not all(math.isfinite(c) for c in candidates):
            raise ValueError("candidates must all be finite.")
        return sorted(set(candidates))
    unique = sorted(set(top_scores))
    midpoints = [(a + b) / 2.0 for a, b in zip(unique, unique[1:], strict=False)]
    return [unique[0] - _BOUNDARY_EPS, *midpoints, unique[-1] + _BOUNDARY_EPS]
