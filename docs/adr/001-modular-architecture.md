# ADR-001: Modular Software Architecture

- **Status:** Accepted

## Context
The system needs to support three comparable pipelines (IR, Zero-Shot LLM, RAG), two tasks (QA and cross-book chapter generation), standalone IR evaluation, and one-at-a-time ablations without duplicating logic.

## Options Considered
1. **Monolithic script (`main.py` + helpers):** fast to prototype, hard to test, swap components, or run clean ablations.
2. **Framework wrapper (LangChain / LlamaIndex):** hides retrieval, fusion, and prompt construction behind abstractions; harder to explain library internals and customize dual-book balancing.
3. **Layered modular package (`src/hybrid_rag_books/`):** each stage is an independent module with typed dataclasses/protocols and dependency injection.

## Architecture Diagram

```mermaid
flowchart LR
    F["fetching/ (BookFetcher)"] --> R["reading/ (BookReader)"]
    R --> C["chunking/ (Chunker)"]
    C --> I["indexing/ (IndexBuilder & Store)"]
    I --> RET["retrieval/ (Retriever)"]
    GEN["generation/ (LLMClient & Prompts)"]

    subgraph systems["systems/"]
        IR["IRSystem"]
        ZS["ZeroShotLLMSystem"]
        RAG["RAGSystem"]
    end

    RET --> IR
    RET --> RAG
    GEN --> ZS
    GEN --> RAG

    IR --> EV["evaluation/ (Evaluator & Plots)"]
    ZS --> EV
    RAG --> EV
```

## Decision
**Option 3 — Layered modular package (`src/hybrid_rag_books/`).**

| Module | Single Responsibility | Key Interface |
|---|---|---|
| `fetching/` | Fetch English books via Gutendex API (preferring `text/plain; charset=utf-8`, with `text/plain` or HTML fallback), enforce 100–400 page filter, split famous vs. little-known, write SHA-256 `manifest.json`. | `BookFetcher.fetch(...)` |
| `reading/` | Read stored book files (plain text primary; optional HTML stripping if a book lacks plain text), normalize encoding/newlines, strip Project Gutenberg headers/footers, detect chapters. | `BookReader.read(book_meta) -> BookDocument` |
| `chunking/` | Split `BookDocument` into overlapping, chapter-aware passages preserving exact provenance (`book_id`, `chapter`, `chunk_id`, `char_span`). | `Chunker.chunk(doc) -> list[Chunk]` |
| `indexing/` | Build, persist, and load sparse (`BM25`), dense (`FAISS`), and chunk metadata store under `index/`. | `IndexBuilder.build(...)` / `IndexStore.load(...)` |
| `retrieval/` | Execute sparse search, dense search, Reciprocal Rank Fusion (RRF), reranking, book-scoped balanced filtering, and calibrated abstention gate (`τ`). | `Retriever.retrieve(query, k, filter_books)` |
| `generation/` | Load the shared ≤4B open LLM once, handle FP16/4-bit config, decoding parameters, and versioned prompt templates. | `LLMClient.generate(messages, ...)` |
| `systems/` | Implement the 3 comparable pipelines (`IRSystem`, `ZeroShotLLMSystem`, `RAGSystem`) behind a shared interface. | `answer_question(...)`, `write_chapter(...)` |
| `evaluation/` | Compute standalone IR metrics (Hit@3, Recall@3, MRR@10), calibrate `τ`, run one-at-a-time ablations, and generate report figures. | `Evaluator.run(...)` |

Thin `main.py` delegates to `hybrid_rag_books.cli`, wiring these modules together for the exact CLI contract (`index`, `questions`, `chapter`, optional `--system ir|llm|rag`).
