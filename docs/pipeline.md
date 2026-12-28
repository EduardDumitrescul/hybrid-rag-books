# Pipeline & Checkpoint Map

- **Status:** Active

This document maps the offline indexing pipeline, online query/chapter pipeline, and evaluation calibration flow for **hybrid-rag-books**, including every stage's module, artifact, size, and measured local timing.

## Offline Indexing Pipeline

```mermaid
flowchart LR
    API["Gutendex & Gutenberg Catalog"] --> F["BookFetcher"]
    F --> B["books/*.txt & data/manifest.json"]
    B --> R["GutenbergTextReader"]
    R --> P["data/cache/books_parsed.jsonl"]
    P --> C["SlidingWindowChunker"]
    C --> CH["data/cache/chunks.jsonl"]
    CH --> BM["BM25Index"]
    CH --> DN["DenseIndex (Qwen3-Embedding-0.6B)"]
    BM --> IDX["index/chunks.jsonl"]
    DN --> IDX
    DN --> VEC["index/dense_vectors.npy"]
```

## Online Query & Chapter Pipeline

```mermaid
flowchart LR
    Q["Question / Outline Line"] --> SP["BM25Index (Sparse)"]
    Q --> DE["DenseIndex (Exact Cosine)"]
    SP --> RRF["Reciprocal Rank Fusion (k=60)"]
    DE --> RRF
    RRF --> RR["Qwen3-Reranker-0.6B ([0, 1])"]
    RR --> G{"Score >= tau?"}
    G -- "No" --> AB["Abstained (not found)"]
    G -- "Yes" --> T{"Task 2 Dual-Book?"}
    T -- "Yes" --> DB["DualBookRetriever (~50/50)"]
    T -- "No" --> H["Top-3 Passages"]
    DB --> SYS["IRSystem / RAGSystem (Qwen3-4B)"]
    H --> SYS
    Q --> ZS["ZeroShotLLMSystem (Qwen3-4B)"]
```

## Abstention Calibration & Evaluation Flow

```mermaid
flowchart LR
    DEV["data/dev_questions.json (150)"] --> EXP["Experiment 03 (Hybrid + Reranker)"]
    EXP --> SW["sweep_abstention_threshold"]
    SW --> TAU["Calibrated tau (max Abstention F1)"]
    TAU --> TEST["data/questions.json (20, held-out)"]
    OUT["data/outline.json (244 x 39993)"] --> T2["Task 2 Cross-Book Chapter"]
```

## Stage Checkpoints

| Stage | Module | Output Artifact | Git | Measured Size | Local Time |
|---|---|---|---|---|---|
| Fetching | `fetching/` | `books/*.txt` | Ignored | `50.7 MB` (120 books) | — |
| Manifest | `fetching/base.py` | `data/manifest.json` | Tracked | `47.9 KB` | — |
| Reading | `reading/` | `data/cache/books_parsed.jsonl` | Ignored | `48.5 MB` (2,686 chapters, 101/120 multi-chapter) | `1.1s` |
| Chunking | `chunking/` | `data/cache/chunks.jsonl` | Ignored | `63 MB` (34,230 chunks) | `2.8s` |
| Sparse Index | `indexing/bm25_index.py` | `index/chunks.jsonl` | Ignored | `63 MB` (shared store) | `2.95s` build / `204–237 ms` query |
| Dense Index | `indexing/dense_index.py` | `index/dense_vectors.npy` + `index/chunks.jsonl` | Ignored | `~140 MB` (`34k x 1024 float32`) | `2.3 ms` query |

> `books/`, `data/cache/`, and `index/` are gitignored and reproducible from `data/manifest.json`. Local CPU sizes/timings (`48.5 MB`, `63 MB`, `1.1s`, `2.8s`, `2.95s`) were measured on the initial `34,364`-chunk cache prior to `_CHAPTER_RE` cleanup (`34,230` chunks on the final Colab T4 index).
>
> **Measured fresh Colab T4 end-to-end wall-clock (`41m 00s` total):** repo setup `7s` · download 120 books `3m 12s` · build sparse + dense index `25m 31s` *(limit `60m`)* · Exp 03 dev calibration (`150` queries) `5m 57s` *(`~2.4s/q`)* · Task 1 QA (`20` Qs × 3) `3m 49s` *(limit `30m`)* · Task 2 chapter (`6` ¶ × 3) `2m 24s` *(limit `30m`)*.
> Both `BM25Index` and `DenseIndex` share one `index/chunks.jsonl` metadata file; neither uses `pickle`.

## Corpus Split Summary

| Group | Count | Download Count (30d) | Words | Est. Pages (`300 w/p`) |
|---|---|---|---|---|
| `famous` | 60 | `24,659–182,729` | `32,119–118,860` | `107–396` |
| `little_known` | 60 | `183–499` | `30,487–119,633` | `102–399` |

## Implemented Modules

| Package | Responsibility |
|---|---|
| `indexing/hf_embedder.py` | Lazy `Qwen/Qwen3-Embedding-0.6B` adapter (last-token pooling, fp16 on CUDA) |
| `retrieval/hf_reranker.py` | Lazy `Qwen/Qwen3-Reranker-0.6B` adapter (yes/no logit probability in `[0, 1]`) |
| `retrieval/dual_book.py` | `DualBookRetriever` wrapper interleaving ~50/50 from two selected books |
| `generation/` | Prompt builders + lazy `HuggingFaceLLMClient` (`Qwen/Qwen3-4B`) |
| `systems/` | `IRSystem`, `ZeroShotLLMSystem`, and `RAGSystem` |
| `evaluation/` | `hit_at_k`, `mrr_at_k`, `abstention_f1`, and `sweep_abstention_threshold` |
| `pipeline.py` & `cli.py` | End-to-end orchestration for `index`, `questions`, and `chapter` |

## Related Docs

- **Datasets & Generation Methodology:** [`docs/datasets.md`](datasets.md)
- **Experiment Log (Exp 01–04):** [`docs/experiments/README.md`](experiments/README.md)
- **Architecture Decision Records:** [`docs/adr/README.md`](adr/README.md)
- **Google Colab T4 Runner:** [`notebooks/colab_runner.ipynb`](../notebooks/colab_runner.ipynb)
