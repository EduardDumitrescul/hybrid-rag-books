"""End-to-end experiment runner for Google Colab T4 (and local dry-run verification).

Downloads missing books from data/manifest.json, builds sparse + dense indexes via the
CLI, runs Experiment 03 (hybrid retrieval + reranker + dev-set abstention calibration),
and executes the required Task 1 (`questions`) and Task 2 (`chapter`) CLI commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

from hybrid_rag_books.cli import main as cli_main
from hybrid_rag_books.evaluation import hit_at_k, mrr_at_k, sweep_abstention_threshold
from hybrid_rag_books.generation import HuggingFaceLLMClient
from hybrid_rag_books.generation.base import LLMClient
from hybrid_rag_books.indexing import BM25Index, DenseIndex, Embedder, HuggingFaceEmbedder
from hybrid_rag_books.retrieval import HuggingFaceReranker, Reranker, reciprocal_rank_fusion

_USER_AGENT = "hybrid-rag-books/1.0"
_CANDIDATE_K = 30
_RERANK_TOP_K = 10


def ensure_books(manifest_path: Path, books_dir: Path) -> tuple[int, int]:
    """Download any missing books listed in manifest_path into books_dir.

    Existing non-empty files are reused so repeated Colab runs skip network I/O.
    Returns (downloaded_count, skipped_count).
    """
    books_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    downloaded = skipped = 0
    for entry in manifest:
        dest = books_dir / f"{entry['book_id']}.txt"
        if dest.exists() and dest.stat().st_size > 0:
            skipped += 1
            continue
        url = entry["source_url"]
        if urllib.parse.urlparse(url).scheme not in {"http", "https"}:
            raise ValueError(f"Unsupported source_url scheme for book {entry['book_id']}: {url}")
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
            data = resp.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(
                f"sha256 mismatch for book {entry['book_id']}: "
                f"expected {entry['sha256']}, got {digest}"
            )
        dest.write_bytes(data)
        downloaded += 1
    return downloaded, skipped


def run_exp03(
    index_dir: Path,
    dev_questions_path: Path,
    output_dir: Path,
    *,
    embedder: Embedder,
    reranker: Reranker,
) -> dict[str, float | str]:
    """Evaluate BM25 + Dense + RRF + Reranker on dev set and calibrate threshold τ."""
    sparse = BM25Index.load(index_dir)
    dense = DenseIndex.load(index_dir)
    dev_questions = json.loads(dev_questions_path.read_text(encoding="utf-8"))
    gold_abstain = [q["kind"] != "answerable" for q in dev_questions]

    reranker_scores: list[float] = []
    book_hits: list[float] = []
    chunk_hits: list[float] = []
    book_mrrs: list[float] = []
    for item in dev_questions:
        query = item["question"]
        s_hits = sparse.search(query, top_k=_CANDIDATE_K)
        d_hits = dense.search(query, embedder, top_k=_CANDIDATE_K)
        fused = reciprocal_rank_fusion([s_hits, d_hits], top_k=_CANDIDATE_K)
        reranked = reranker.rerank(query, fused, top_k=_RERANK_TOP_K)
        reranker_scores.append(reranked[0].score if reranked else 0.0)
        if item["kind"] == "answerable":
            book_ids = [str(h.chunk.book_id) for h in reranked]
            chunk_ids = [h.chunk.chunk_id for h in reranked]
            book_hits.append(hit_at_k(book_ids, frozenset({str(item["target_book"])}), k=3))
            chunk_hits.append(hit_at_k(chunk_ids, frozenset({item["target_chunk"]}), k=3))
            book_mrrs.append(mrr_at_k(book_ids, frozenset({str(item["target_book"])}), k=10))

    if not book_hits:
        raise ValueError("dev_questions must contain at least one answerable question.")

    cal = sweep_abstention_threshold(reranker_scores, gold_abstain)
    summary: dict[str, float | str] = {
        "experiment": "exp03_hybrid_reranker_dev",
        "book_hit_at_3": round(sum(book_hits) / len(book_hits), 4),
        "chunk_hit_at_3": round(sum(chunk_hits) / len(chunk_hits), 4),
        "book_mrr_at_10": round(sum(book_mrrs) / len(book_mrrs), 4),
        "calibrated_threshold": round(cal.threshold, 4),
        "abstention_precision": round(cal.scores.precision, 4),
        "abstention_recall": round(cal.scores.recall, 4),
        "abstention_f1": round(cal.scores.f1, 4),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "exp03_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_pipeline(
    *,
    manifest_path: Path,
    books_dir: Path,
    index_dir: Path,
    dev_questions_path: Path,
    test_questions_path: Path,
    outline_path: Path,
    output_dir: Path,
    rebuild_index: bool = False,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    llm: LLMClient | None = None,
) -> dict[str, float | str]:
    """Execute download, index, Experiment 03, Task 1 QA, and Task 2 chapter steps."""
    downloaded, skipped = ensure_books(manifest_path, books_dir)
    print(f"Books ready: {downloaded} downloaded, {skipped} cached.")

    active_embedder = embedder if embedder is not None else HuggingFaceEmbedder(batch_size=32)
    active_reranker = reranker if reranker is not None else HuggingFaceReranker(batch_size=8)
    # Reuse one LLM instance across Task 1 and Task 2 to avoid loading Qwen3-4B twice on T4.
    active_llm = llm if llm is not None else HuggingFaceLLMClient()

    index_ready = (index_dir / "dense_vectors.npy").exists() and (
        index_dir / "chunks.jsonl"
    ).exists()
    if rebuild_index or not index_ready:
        cli_main(
            ["index", "--books", str(books_dir), "--index", str(index_dir)],
            embedder=active_embedder,
        )

    summary = run_exp03(
        index_dir,
        dev_questions_path,
        output_dir,
        embedder=active_embedder,
        reranker=active_reranker,
    )
    print(json.dumps(summary, indent=2))

    cli_main(
        [
            "questions",
            "--input",
            str(test_questions_path),
            "--output",
            str(output_dir / "answers.json"),
            "--index",
            str(index_dir),
        ],
        embedder=active_embedder,
        reranker=active_reranker,
        llm=active_llm,
    )
    cli_main(
        [
            "chapter",
            "--input",
            str(outline_path),
            "--output",
            str(output_dir / "chapter.json"),
            "--index",
            str(index_dir),
        ],
        embedder=active_embedder,
        reranker=active_reranker,
        llm=active_llm,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for running the full Colab experiment pipeline."""
    parser = argparse.ArgumentParser(description="Run hybrid-rag-books experiments end to end.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--books", type=Path, default=Path("books"))
    parser.add_argument("--index", type=Path, default=Path("index"))
    parser.add_argument("--dev-questions", type=Path, default=Path("data/dev_questions.json"))
    parser.add_argument("--test-questions", type=Path, default=Path("data/questions.json"))
    parser.add_argument("--outline", type=Path, default=Path("data/outline.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/colab"))
    parser.add_argument("--rebuild-index", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the end-to-end experiment pipeline."""
    args = build_parser().parse_args(argv)
    run_pipeline(
        manifest_path=args.manifest,
        books_dir=args.books,
        index_dir=args.index,
        dev_questions_path=args.dev_questions,
        test_questions_path=args.test_questions,
        outline_path=args.outline,
        output_dir=args.output,
        rebuild_index=args.rebuild_index,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
