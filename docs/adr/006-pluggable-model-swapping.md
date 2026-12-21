# ADR-006: Pluggable Model & Component Swapping

- **Status:** Accepted

## Context
To run clean one-at-a-time ablations (comparing LLMs, dense embedders, sparse retrievers, rerankers, and chunking strategies) and switch backends without modifying pipeline code, every model-backed component must be swappable purely through configuration.

## Options Considered & Trade-offs

| Approach | Pros | Cons |
|---|---|---|
| Hardcoded model calls inside `systems/` | Fast to write initially. | Every ablation requires editing core pipeline code; high bug risk. |
| **Python `Protocol` interfaces + registry factories driven by YAML config** | Zero-touch swapping via `--config`; strong typing without inheritance bloat; trivial to inject fakes in CPU unit tests. | Small upfront boilerplate (one `protocols.py` + thin factory per module). |
| Heavy DI framework (e.g., Hydra / Dependency Injector) | Rich CLI overrides out of the box. | Extra dependencies and indirection overhead for a small codebase. |

## Decision
**`Protocol` interfaces + lightweight registry factories configured via YAML (`--config`).**
- Core pipeline modules depend only on narrow interfaces (`Embedder`, `Reranker`, `SparseRetriever`, `DenseRetriever`, `LLMClient`, `Chunker`).
- Concrete backends (e.g., `qwen3_embedding`, `bge_hf`, `qwen3_reranker`, `cross_encoder`, `bm25`, `qwen3_llm`, `hf_causal_llm`) register by name in their module's factory.
- Swapping any model for an experiment or ablation is a single YAML edit (or passing `--config configs/ablation_*.yaml`), with no changes to `retrieval/`, `systems/`, or `evaluation/`.
