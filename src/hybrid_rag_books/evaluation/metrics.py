"""Standalone IR and abstention evaluation metrics (no GPU required)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class AbstentionScores:
    """Precision, recall, and F1 treating abstention (should abstain) as positive."""

    precision: float
    recall: float
    f1: float


def hit_at_k(ranked_ids: Sequence[str], relevant_ids: frozenset[str], k: int = 3) -> float:
    """Return 1.0 if any relevant ID appears in ranked_ids[:k], else 0.0."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not relevant_ids:
        raise ValueError("relevant_ids must be non-empty.")
    return 1.0 if any(doc_id in relevant_ids for doc_id in ranked_ids[:k]) else 0.0


def mrr_at_k(ranked_ids: Sequence[str], relevant_ids: frozenset[str], k: int = 10) -> float:
    """Return 1/rank of the first relevant ID inside ranked_ids[:k], else 0.0."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not relevant_ids:
        raise ValueError("relevant_ids must be non-empty.")
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def abstention_f1(
    gold_should_abstain: Sequence[bool],
    pred_abstained: Sequence[bool],
) -> AbstentionScores:
    """Compute precision, recall, and F1 for binary abstention decisions."""
    if not gold_should_abstain:
        raise ValueError("Inputs must be non-empty.")
    if len(gold_should_abstain) != len(pred_abstained):
        raise ValueError(
            f"Length mismatch: gold={len(gold_should_abstain)}, pred={len(pred_abstained)}"
        )

    tp = sum(g and p for g, p in zip(gold_should_abstain, pred_abstained, strict=True))
    fp = sum((not g) and p for g, p in zip(gold_should_abstain, pred_abstained, strict=True))
    fn = sum(g and (not p) for g, p in zip(gold_should_abstain, pred_abstained, strict=True))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return AbstentionScores(precision=precision, recall=recall, f1=f1)
