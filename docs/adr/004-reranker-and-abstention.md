# ADR-004: Reranker & Abstention Gate

- **Status:** Accepted

## Context
The reranker serves two critical roles:
1. Promote the true answer passage into the **top 3** for both IR and RAG.
2. Produce calibrated relevance scores to drive the **abstention threshold `τ`** (`"not found"` for the 4 on-topic unanswerable and 2 general unrelated questions).

## Options Considered & Trade-offs

| Model | Params | Architecture | MTEB-R (EN) | License | Key Pros | Key Cons |
|---|---|---|---|---|---|---|
| **`Qwen/Qwen3-Reranker-0.6B`** | 0.6B | Instruction-aware LLM reranker | **65.80** | Apache 2.0 | **+8.77** over BGE-reranker-v2-m3 at the same 0.6B size; 32K context; permissive Apache 2.0; excels at nuanced query–passage alignment. | Pairwise scoring is slower than listwise on huge candidate pools (negligible for top-25/30 on 20 queries). |
| `jinaai/jina-reranker-v3` / `v3.5` | ~0.6B | Listwise ("last but not late") | Very strong | **CC-BY-NC-4.0** | Ultra-fast listwise scoring of many candidates at once. | Non-commercial license; custom architecture code requires `trust_remote_code`. |
| `BAAI/bge-reranker-v2-m3` | 568M | XLM-R cross-encoder | 57.03 | Apache 2.0 | Battle-tested RAG standard; native `sentence-transformers` support. | Substantially lower English MTEB-R than Qwen3-Reranker-0.6B. |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 22M | BERT cross-encoder | Lower | Apache 2.0 | Blazing fast baseline. | Weakest separation on literary / unanswerable queries. |

## Decision
**Primary: `Qwen/Qwen3-Reranker-0.6B`** (scores top-25 RRF candidates in FP16; probability of `"yes"` token provides a naturally bounded `[0, 1]` score for abstention calibration `τ`).
- **Ablation baseline:** `BAAI/bge-reranker-v2-m3` or `cross-encoder/ms-marco-MiniLM-L-6-v2` to quantify reranker accuracy vs. latency.
