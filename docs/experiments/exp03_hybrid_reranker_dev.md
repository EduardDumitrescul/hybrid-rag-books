# Experiment 03: Hybrid Retrieval (BM25 + Dense + RRF) + Reranker on Dev Set

- **Date:** 2026-12-28 (fresh hard-negative run)
- **Hardware:** Google Colab T4 (16 GB VRAM, `float16`)
- **Corpus:** 120 books (`34,230` chunks, clean `_CHAPTER_RE` with `0` bogus `'I <lower>'` headings)
- **Questions:** [`data/dev_questions.json`](../../data/dev_questions.json) (120 paraphrased answerable, 1 per book: 60 famous, 60 little-known; 20 period-plausible on-topic unanswerable; 10 general unrelated)
- **System:** `BM25Index` + `DenseIndex` (`Qwen/Qwen3-Embedding-0.6B`) + RRF (`k=60`, `top_k=30`) + `HuggingFaceReranker` (`Qwen/Qwen3-Reranker-0.6B`, `logits_to_keep=1`)
- **Raw Outputs:** `outputs/exp03_summary.json`, `outputs/experiments/exp03_hybrid_reranker_dev.json`

## Summary Metrics (vs. Exp 02 BM25 Baseline)

| Metric | Exp 02: BM25 Only | **Exp 03: Hybrid + Reranker** | Gain |
|---|---:|---:|---:|
| **Book Hit@3** (120 answerable) | `0.7667` (92/120) | **`0.9833`** (118/120) | **`+0.2166`** |
| **Book MRR@10** (120 answerable) | `0.7474` | **`0.9694`** | **`+0.2220`** |
| **Chunk Hit@3** *(re-indexed IDs)* | `0.5083` (61/120) | `0.6250` (75/120) | `N/A (re-indexed IDs)` |
| **Calibrated threshold `τ`** | *uncalibratable* | **`0.5583`** | — |
| **Abstention Precision** | — | **`0.9600`** | — |
| **Abstention Recall** | — | **`0.8000`** | — |
| **Abstention F1** | — | **`0.8727`** | — |

> **Re-indexing note:** After fixing `_CHAPTER_RE` (removing 265 bogus `'I '` chapter splits), chapter numbers shifted on several books (e.g., `40002:2:0` became `40002:0:78`), so exact `target_chunk` ID string matches in `data/dev_questions.json` undercount true passage recall (on the pre-cleanup `34,364`-chunk index, Chunk Hit@3 was `0.9083`, `+0.4000` over BM25). Book-level metrics (**`0.9833` Hit@3**, **`0.9694` MRR@10**) are completely unaffected by chapter re-indexing.

## Key Findings

1. **Near-perfect book-level paraphrase retrieval:** Hybrid + Reranker retrieves the right book in top-3 for **`118 / 120` books (`98.3%`)** at **`0.9694` MRR@10**.
2. **Realistic abstention under period-plausible hard negatives:** Upgrading `d121`–`d140` from modern anachronisms to period-plausible absent facts lowered dev Abstention Recall from `0.9333` to **`0.8000`** while keeping Precision high at **`0.9600`** (**F1 = `0.8727`** at `τ = 0.5583`).
