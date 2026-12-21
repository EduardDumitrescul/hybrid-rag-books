# ADR-002: Shared Open-Weight LLM (≤ 4B Parameters)

- **Status:** Accepted

## Context
Both the Zero-Shot and RAG systems must use the exact same open-weight model with **at most 4B parameters**, running comfortably inside a 16 GB Colab T4 GPU.

## Options Considered & Trade-offs

| Model | Total Params | Effective / Active Params | License / Gated | Key Pros | Key Cons / Rule Risk |
|---|---|---|---|---|---|
| **`Qwen/Qwen3-4B`** | **4.0B** (3.6B non-embed) | 4.0B | Apache 2.0 / Ungated | Latest dense text-only Qwen3; supports toggleable *thinking* vs. *non-thinking* mode; native 32K context (131K YaRN); ~8 GB FP16 / ~3.5 GB 4-bit NF4 on T4. | Right at 4.0B total (safe for `≤ 4B`). |
| `Qwen/Qwen3.5-4B` | ~4.7B | ~4.0B | Apache 2.0 / Ungated | Newer hybrid Gated DeltaNet + multimodal foundation; strong agentic reasoning. | **Exceeds 4B total** (~4.7B); extra vision weights unused for text-only books. |
| `google/gemma-4-E2B-it` | ~5.1B (incl. PLE tables) | ~2.3B effective | Apache 2.0 / Ungated | Very fast edge design, native multimodal, 128K context. | **Total parameter count > 4B** if checked strictly (`sum(p.numel())`); weaker raw text quality than 4B dense. |
| `google/gemma-4-E4B-it` | ~8.0B (incl. PLE tables) | ~4.5B effective | Apache 2.0 / Ungated | Very capable edge model, 128K context. | **Exceeds 4B** both effectively (4.5B) and in total (8.0B). |
| `google/gemma-4-26B-A4B-it` | ~26B | ~3.8B–4B active | Apache 2.0 / Ungated | MoE with high quality and 4B active compute. | **~26B total params** violates `≤ 4B` limit and needs aggressive quantization for 16 GB T4. |
| `meta-llama/Llama-3.2-3B-Instruct` | 3.21B | 3.21B | Llama 3.2 / **Gated** | Fluent prose for Task 2 chapters, safely under 4B. | Older generation; gated (requires HF token on Colab). |
| `Qwen/Qwen2.5-3B-Instruct` | 3.09B | 3.09B | Apache 2.0 / Ungated | Very safe margin under 4B; reliable citations. | Older generation than Qwen3; weaker reasoning/nuance. |

## Decision
**Primary: `Qwen/Qwen3-4B`** (with **non-thinking mode** as default for fast, concise QA/RAG and grounded chapter generation; optional **thinking mode** as an ablation experiment).
- **Why not Gemma 4?** Every Gemma 4 variant exceeds **4B total parameters** due to Per-Layer Embedding (PLE) tables (`E2B` ≈ 5.1B total, `E4B` ≈ 8.0B total) or MoE total size (`26B A4B` ≈ 26B total).
- **Why not Qwen3.5-4B?** Its ~4.7B total parameters (including multimodal components) exceed a strict 4B cap.

## Smaller Comparison Models (Scaling & Local Dev)
All from the same Qwen3 family (Apache 2.0, ungated, identical tokenizer/chat template) so size is the only variable changed in ablations:

| Model | Total Params | Approx. FP16 Memory | Purpose |
|---|---|---|---|
| `Qwen/Qwen3-1.7B` | 1.7B | ~3.4 GB | Mid-tier scaling comparison (Colab T4 & laptop dev) |
| `Qwen/Qwen3-0.6B` | 0.6B | ~1.2 GB | Tiny baseline to test how much RAG lifts small models; ultra-fast local smoke tests |

This lets us plot a clean **parameter-scaling vs. grounding** curve (0.6B → 1.7B → 4B) across famous vs. little-known books.
