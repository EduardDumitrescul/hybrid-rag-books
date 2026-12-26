# Pipeline & Checkpoint Map

- **Status:** Active

This document maps the offline data/indexing pipeline and the online query pipeline for **hybrid-rag-books**, including every stage's contract, checkpoint artifact, disk footprint, and measured local timing.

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
    CH --> DN["DenseIndex (Embedder)"]
    BM --> IDX["index/chunks.jsonl"]
    DN --> IDX
    DN --> VEC["index/dense_vectors.npy"]
```

## Online Query Pipeline

```mermaid
flowchart LR
    Q["Query / Outline Line"] --> SP["BM25Index (Sparse)"]
    Q --> DE["DenseIndex (Cosine)"]
    SP --> RRF["Reciprocal Rank Fusion"]
    DE --> RRF
    RRF --> RR["Reranker"]
    RR --> G{"Score >= threshold?"}
    G -- "No" --> AB["Abstained (not found)"]
    G -- "Yes" --> OUT["Top-3 Passages / RAG Context"]
```

## Stage Checkpoints

| Stage | Module | Output Artifact | Git | Measured Size | Local Time |
|---|---|---|---|---|---|
| Fetching | `fetching/` | `books/*.txt` | Ignored | `50.7 MB` (120 books) | — |
| Manifest | `fetching/base.py` | `data/manifest.json` | Tracked | `47.9 KB` | — |
| Reading | `reading/` | `data/cache/books_parsed.jsonl` | Ignored | `48.5 MB` (3,066 chapters) | `1.1s` |
| Chunking | `chunking/` | `data/cache/chunks.jsonl` | Ignored | `63 MB` (34,364 chunks) | `2.8s` |
| Sparse Index | `indexing/bm25_index.py` | `index/chunks.jsonl` | Ignored | `63 MB` (shared store) | `3.4s` build / `112 ms` query |
| Dense Index | `indexing/dense_index.py` | `index/dense_vectors.npy` + `index/chunks.jsonl` | Ignored | `~140 MB` (`34k x 1024 float32`) | `2.3 ms` query |

> `books/`, `data/cache/`, and `index/` are gitignored and reproducible from `data/manifest.json`.
> Both `BM25Index` and `DenseIndex` share one `index/chunks.jsonl` metadata file; neither uses `pickle`.

## Corpus Split Summary

| Group | Count | Download Count (30d) | Words | Est. Pages (`300 w/p`) |
|---|---|---|---|---|
| `famous` | 60 | `24,659–182,729` | `32,119–118,860` | `107–396` |
| `little_known` | 60 | `183–499` | `30,487–119,633` | `102–399` |

## Pending Stages

- **Embedding / Reranker / LLM adapters** (`Qwen3-Embedding-0.6B`, `Qwen3-Reranker-0.6B`, `Qwen3-4B`) — run on Google Colab T4.
- **`generation/`** — `LLMClient` contract and versioned QA/chapter prompts.
- **`systems/`** — `IRSystem`, `ZeroShotLLMSystem`, and `RAGSystem`.
- **`evaluation/`** — threshold calibration, metrics, ablations, and report figures.
