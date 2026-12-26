# Experiment 02: BM25-Only Baseline on Paraphrased Dev Set (150 Questions)

- **Date:** 2026-12-26
- **Questions:** [`data/dev_questions.json`](../../data/dev_questions.json) (120 paraphrased answerable, 1 per book: 60 famous, 60 little-known; 20 on-topic unanswerable; 10 general unrelated)
- **Corpus:** 120 books (`34,364` chunks from `data/cache/chunks.jsonl`)
- **System:** `BM25Index` (`rank-bm25`, `BM25Okapi`, CPU)
- **Raw Output:** `outputs/experiments/exp02_bm25_dev_paraphrased.json`

For generation methodology, model details, and quality audits, see [`docs/datasets.md`](../datasets.md).

## Summary Metrics

| Metric | Value |
|---|---|
| Index build time / mean latency | `2.95s` / `237.3 ms` |
| **Book Hit@3** (120 answerable) | **`0.7667`** (92/120) |
| **Book MRR@10** (120 answerable) | **`0.7474`** |
| **Chunk Hit@3** (120 answerable) | **`0.5083`** (61/120) |
| **Chunk MRR@10** (120 answerable) | **`0.4302`** |
| Famous Book Hit@3 (60) | `0.7000` (42/60) |
| Little-known Book Hit@3 (60) | `0.8333` (50/60) |
| Famous Chunk Hit@3 (60) | `0.5000` (30/60) |
| Little-known Chunk Hit@3 (60) | `0.5167` (31/60) |
| Min answerable top-1 score | **`22.60`** |
| Max unanswerable/unrelated top-1 score | **`45.15`** |

## Key Findings

1. **Consistent baseline across dev and test:** Paraphrased dev `Book Hit@3 = 0.7667` and `Book MRR@10 = 0.7474` align closely with the balanced 20-question test set (`exp01`).
2. **BM25 retrieves `little_known` books better than `famous` books:** Across all 120 books, `little_known` beats `famous` on Book Hit@3 (`0.8333` vs. `0.7000`) and Book MRR@10 (`0.8032` vs. `0.6916`). Niche vocabulary likely yields higher BM25 IDF specificity than shared classic-fiction diction.
3. **Raw BM25 abstention fails under paraphrase:** The score overlap spans **`22.60`** (min answerable) vs. **`45.15`** (max unanswerable) — reinforcing the need for a calibrated reranker gate (`Qwen3-Reranker-0.6B`).

## Next Experiment

**Experiment 03 — Dense & Hybrid (RRF) Retrieval on Google Colab T4:** run `HuggingFaceEmbedder` (`Qwen/Qwen3-Embedding-0.6B`) on all `34,364` chunks to build `index/dense_vectors.npy`, then compare **BM25 vs. Dense vs. Hybrid (RRF)** on both `data/questions.json` and `data/dev_questions.json`.
