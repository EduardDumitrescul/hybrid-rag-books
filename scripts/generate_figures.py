"""Generate publication-quality PNG figures from verified experiment JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("docs/figures")


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)


def plot_dev_retrieval(exp02: dict[str, object], exp03: dict[str, object]) -> None:
    """Compare BM25 baseline vs. Hybrid + Reranker on the 150-question dev set."""
    metrics = ["Book Hit@3", "Book MRR@10"]
    bm25_vals = [float(exp02["book_hit_at_3"]), float(exp02["book_mrr_at_10"])]
    hybrid_vals = [float(exp03["book_hit_at_3"]), float(exp03["book_mrr_at_10"])]

    x = np.arange(len(metrics))
    width = 0.34
    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    b1 = ax.bar(x - width / 2, bm25_vals, width, label="BM25 only (Exp 02)", color="#94a3b8")
    b2 = ax.bar(
        x + width / 2,
        hybrid_vals,
        width,
        label="Hybrid + Qwen3-Reranker-0.6B (Exp 03)",
        color="#2563eb",
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_ylim(0, 1.14)
    ax.set_xticks(x, metrics)
    ax.set_ylabel("Score")
    ax.set_title("Dev-Set Retrieval (120 Books, Paraphrased Queries)", pad=28)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=8.5,
    )
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_dev_retrieval.png", dpi=200)
    plt.close(fig)


def plot_task1_breakdown(exp04: dict[str, object]) -> None:
    """Plot Task 1 rubric scores by category for IR, Zero-Shot, and RAG."""
    cats = exp04["by_category"]
    assert isinstance(cats, dict)
    labels = [
        "Famous\n(max 7)",
        "Little-known\n(max 7)",
        "On-topic\nunans. (max 4)",
        "General\nunrel. (max 2)",
    ]
    keys = [
        "famous_answerable_7",
        "little_known_answerable_7",
        "on_topic_unanswerable_4",
        "general_unrelated_2",
    ]
    ir_vals = [float(cats[k]["ir"]) for k in keys]
    llm_vals = [float(cats[k]["llm"]) for k in keys]
    rag_vals = [float(cats[k]["rag"]) for k in keys]

    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    b_ir = ax.bar(x - width, ir_vals, width, label="IR (τ = 0.5418)", color="#0f766e")
    b_llm = ax.bar(x, llm_vals, width, label="Zero-Shot Qwen3-4B", color="#dc2626")
    b_rag = ax.bar(x + width, rag_vals, width, label="RAG Qwen3-4B", color="#2563eb")

    for bars in (b_ir, b_llm, b_rag):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.12,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_ylim(0, 8.1)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Rubric Points")
    ax.set_title("Task 1 QA Scores by Category (data/questions.json, Total = 20)")
    ax.legend(frameon=False, loc="upper right")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_task1_scores.png", dpi=200)
    plt.close(fig)


def plot_reranker_scores(
    questions: list[dict[str, object]],
    raw_scores: dict[str, float],
    tau: float,
) -> None:
    """Plot pre-threshold top-1 reranker score separation against calibrated τ."""
    ans_ids, ans_scores = [], []
    neg_ids, neg_scores = [], []
    for q in questions:
        qid = str(q["id"])
        top_score = float(raw_scores[qid])
        if q["kind"] == "answerable":
            ans_ids.append(qid)
            ans_scores.append(top_score)
        else:
            neg_ids.append(qid)
            neg_scores.append(top_score)

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.scatter(
        range(len(ans_scores)),
        ans_scores,
        color="#2563eb",
        s=55,
        label="Answerable",
    )
    ax.scatter(
        range(len(ans_scores), len(ans_scores) + len(neg_scores)),
        neg_scores,
        color="#dc2626",
        marker="x",
        s=65,
        linewidths=2,
        label="Unanswerable / General",
    )
    ax.axhline(
        tau,
        color="#111827",
        linestyle="--",
        linewidth=1.4,
        label=f"Live Gate τ = {tau:.4f}",
    )

    all_ids = ans_ids + neg_ids
    ax.set_xticks(range(len(all_ids)), all_ids, fontsize=8)
    ax.set_ylim(-0.08, 1.12)
    ax.set_ylabel("Raw Top-1 Reranker Score")
    ax.set_title("Task 1 Pre-Threshold Reranker Scores vs. Abstention Gate", pad=26)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8.5,
    )
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_reranker_abstention.png", dpi=200)
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exp02_path = Path("outputs/experiments/exp02_bm25_dev_paraphrased.json")
    exp03_path = Path("outputs/experiments/exp03_hybrid_reranker_dev.json")
    exp04_path = Path("outputs/experiments/exp04_task1_scoring.json")
    exp02 = json.loads(exp02_path.read_text(encoding="utf-8"))
    exp03 = json.loads(exp03_path.read_text(encoding="utf-8"))
    exp04 = json.loads(exp04_path.read_text(encoding="utf-8"))
    questions = json.loads(Path("data/questions.json").read_text(encoding="utf-8"))
    raw_scores = {k: float(v) for k, v in exp04["raw_top1_reranker_scores"].items()}

    plot_dev_retrieval(exp02, exp03)
    plot_task1_breakdown(exp04)
    plot_reranker_scores(questions, raw_scores, float(exp04["abstention_threshold"]))
    print(f"Generated 3 figures in {OUT_DIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
