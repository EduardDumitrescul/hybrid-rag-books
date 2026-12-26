# Experiment 03: Hybrid Retrieval (BM25 + Dense + RRF) + Reranker on Dev Set

- **Date:** 2026-12-26
- **Hardware:** Google Colab T4 (16 GB VRAM, `float16`)
- **Questions:** [`data/dev_questions.json`](../../data/dev_questions.json) (120 paraphrased answerable, 1 per book: 60 famous, 60 little-known; 20 on-topic unanswerable; 10 general unrelated)
- **System:** `BM25Index` + `DenseIndex` (`Qwen/Qwen3-Embedding-0.6B`) + RRF (`k=60`, `top_k=30`) + `HuggingFaceReranker` (`Qwen/Qwen3-Reranker-0.6B`, `logits_to_keep=1`)
- **Raw Output:** `outputs/experiments/exp03_hybrid_reranker_dev.json`

## Summary Metrics (vs. Exp 02 BM25 Baseline)

| Metric | Exp 02: BM25 Only | **Exp 03: Hybrid + Reranker** | Gain |
|---|---:|---:|---:|
| **Book Hit@3** (120 answerable) | `0.7667` (92/120) | **`0.9750`** (117/120) | **`+0.2083`** |
| **Chunk Hit@3** (120 answerable) | `0.5083` (61/120) | **`0.9083`** (109/120) | **`+0.4000`** |
| **Book MRR@10** (120 answerable) | `0.7474` | **`0.9628`** | **`+0.2154`** |
| **Calibrated threshold `τ`** | *uncalibratable* | **`0.5418`** | — |
| **Abstention Precision** | — | **`0.9333`** | — |
| **Abstention Recall** | — | **`0.9333`** | — |
| **Abstention F1** | — | **`0.9333`** | — |

## Key Findings

1. **Massive paraphrase recovery:** Adding dense embeddings (`Qwen3-Embedding-0.6B`), RRF fusion, and cross-encoder reranking (`Qwen3-Reranker-0.6B`) raises **Chunk Hit@3 by +40.0 points** (`50.8% → 90.8%`) and **Book Hit@3 by +20.8 points** (`76.7% → 97.5%`) across all 120 books.
2. **Sharp, well-calibrated abstention gate:** Unlike raw BM25 scores (which overlapped from `22.60` to `45.15`), bounded `[0, 1]` reranker probabilities cleanly separate answerable from unanswerable queries at **`τ = 0.5418`**, achieving **Precision = Recall = F1 = `0.9333`** on the 150-question dev set with zero test leakage.
3. **Engineering note on T4 VRAM:** Adding `logits_to_keep=1` in `HuggingFaceReranker` eliminated a `~2.44 GB` `lm_head` allocation spike, keeping `Embedding (0.6B) + Reranker (0.6B) + Qwen3-4B` comfortably inside 15 GB T4 VRAM.
