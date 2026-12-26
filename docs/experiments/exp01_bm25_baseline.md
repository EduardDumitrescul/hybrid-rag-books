# Experiment 01: BM25-Only Baseline (120 Books, Verified 20 Questions)

- **Date:** 2026-12-26
- **Questions:** [`data/questions.json`](../../data/questions.json) (14 answerable: 7 famous, 7 little-known, each with 1 paraphrase query; 4 on-topic unanswerable; 2 general unrelated)
- **Corpus:** 120 books (`34,364` chunks from `data/cache/chunks.jsonl`)
- **System:** `BM25Index` (`rank-bm25`, `BM25Okapi`, CPU)
- **Raw Output:** `outputs/experiments/exp01_bm25_baseline.json`

## Summary Metrics

| Metric | Value |
|---|---|
| Index build time | `2.96s` |
| Mean query latency | `203.6 ms` |
| Book Hit@3 (14 answerable) | **`0.8571`** (12/14) |
| Book MRR@10 (14 answerable) | **`0.7946`** |
| Famous Hit@3 (7) | `0.7143` (5/7) |
| Little-known Hit@3 (7) | `1.0000` (7/7) |
| Min answerable top-1 score | `24.05` (`q02`, Baker Street) |
| Max unanswerable/unrelated top-1 score | `37.84` (`q17`, *For the Soul of Rafael* Oscar) |

## Per-Query Results

| ID | Kind | Group | Target Book | Top-3 Books | Top Score | Hit@3 | MRR@10 |
|---|---|---|---|---|---|---|---|
| `q01` | answerable | famous | `84` | `84, 84, 84` | `30.91` | `1.0` | `1.0` |
| `q02` | answerable | famous | `1661` | `1661, 1661, 1661` | `24.05` | `1.0` | `1.0` |
| `q03` | answerable (paraphrase) | famous | `84` | `39987, 120, 40003` | `37.89` | **`0.0`** | **`0.0`** |
| `q04` | answerable | famous | `23` | `23, 23, 23` | `67.65` | `1.0` | `1.0` |
| `q05` | answerable | famous | `35` | `40148, 40027, 40010` | `34.07` | **`0.0`** | `0.125` |
| `q06` | answerable | famous | `55` | `55, 55, 55` | `37.54` | `1.0` | `1.0` |
| `q07` | answerable | famous | `174` | `174, 174, 174` | `35.64` | `1.0` | `1.0` |
| `q08` | answerable | little_known | `39987` | `39987, 40116, 40124` | `46.46` | `1.0` | `1.0` |
| `q09` | answerable | little_known | `39993` | `2148, 39993, 78020` | `56.16` | `1.0` | `0.5` |
| `q10` | answerable | little_known | `39995` | `39995, 39995, 39995` | `40.74` | `1.0` | `1.0` |
| `q11` | answerable | little_known | `40001` | `40001, 23, 1232` | `74.76` | `1.0` | `1.0` |
| `q12` | answerable | little_known | `40002` | `40002, 40002, 40002` | `47.53` | `1.0` | `1.0` |
| `q13` | answerable | little_known | `40003` | `40003, 40003, 40003` | `65.32` | `1.0` | `1.0` |
| `q14` | answerable (paraphrase) | little_known | `39995` | `78020, 39995, 40121` | `59.05` | `1.0` | `0.5` |
| `q15` | on_topic_unanswerable | — | — | `244, 244, 1661` | `30.46` | — | — |
| `q16` | on_topic_unanswerable | — | — | `39987, 39987, 40026` | `33.10` | — | — |
| `q17` | on_topic_unanswerable | — | — | `39995, 40159, 45` | `37.84` | — | — |
| `q18` | on_topic_unanswerable | — | — | `55, 55, 55` | `35.34` | — | — |
| `q19` | general_unrelated | — | — | `205, 408, 78020` | `32.22` | — | — |
| `q20` | general_unrelated | — | — | `174, 40176, 16` | `20.35` | — | — |

## Key Findings

1. **Both groups show real lexical ranking misses:** Famous = **`5/7`** (misses `q03`, `q05`); Little-known = **`7/7`** Hit@3 but two queries drop to rank #2 (`q09` after stripping the book title, and paraphrase `q14`, both `MRR = 0.5`).
2. **Paraphrases and title removal expose BM25's limits**, giving clear headroom for **Dense + Hybrid (RRF) + Reranker** in Experiment 03.
3. **Uncalibratable raw BM25 scores for abstention:** All 4 on-topic unanswerable queries (`30.46–37.84`) outscored valid answerable queries (`q02`: `24.05`, `q01`: `30.91`).

## Next Experiment

**Experiment 03 — Dense vs. Hybrid (RRF) on Colab T4:** build `index/dense_vectors.npy` with `Qwen/Qwen3-Embedding-0.6B` and compare BM25 vs. Dense vs. Hybrid (RRF) on both `data/questions.json` and `data/dev_questions.json`.
