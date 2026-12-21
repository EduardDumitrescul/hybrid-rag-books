# ADR-003: Dense Embedding Model

- **Status:** Accepted

## Context
We need strong semantic recall over ~100–120 English literary books (~50k–65k chunks of ~300–350 words) while finishing the entire `index` command comfortably under the 60-minute Colab T4 budget.

## Options Considered & Trade-offs

| Model | Params | Context | License | Key Pros | Key Cons |
|---|---|---|---|---|---|
| **`Qwen/Qwen3-Embedding-0.6B`** | 0.6B | 32K | Apache 2.0 | Top sub-1B MTEB v2 quality; **instruction-aware**; **Matryoshka (MRL)** flexible dims; shares ecosystem with Qwen3-Reranker. | Slower indexing than 33M–110M models (~10–20 min on T4 in FP16 with batching). |
| `BAAI/bge-base-en-v1.5` | 110M | 512 | MIT | Very fast on T4 (~4–5 min); strong English retrieval baseline. | Older (2023), 512-token limit, no instruction-awareness. |
| `BAAI/bge-small-en-v1.5` | 33M | 512 | MIT | Ultra-fast (~2 min on T4); tiny FAISS index. | Lower semantic nuance on literary prose. |
| `microsoft/harrier-oss-v1` (0.6B) | 0.6B | Long | MIT | Very strong MTEB v2 scores, permissive MIT license. | Less tightly paired with Qwen3 reranker family. |

## Decision
**Primary: `Qwen/Qwen3-Embedding-0.6B`** (FP16 batched on T4, configurable MRL dim, default full 1024d with `IndexFlatIP` on L2-normalized vectors).
- **Ablation baseline:** `BAAI/bge-small-en-v1.5` (quantifies exact recall vs. indexing-time trade-off on Colab T4).
- **Fallback rule:** If benchmarking on T4 shows `Qwen3-Embedding-0.6B` exceeds 25 min for the full corpus, enable smaller MRL dims or switch default config to `BAAI/bge-base-en-v1.5`.
