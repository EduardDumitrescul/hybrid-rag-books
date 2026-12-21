# ADR-005: Sparse Retrieval, Fusion & Index Storage

- **Status:** Accepted

## Context
We need exact lexical matching alongside dense embeddings, a parameter-light fusion method, and transparent on-disk index persistence for ~100–120 books (~50k–65k chunks).

## Options Considered & Trade-offs

| Choice | Pros | Cons |
|---|---|---|
| **`rank-bm25` + `FAISS` (`IndexFlatIP`) + custom RRF (`k=60`)** | Zero black-box overhead; exact cosine search (instant for ~60k vectors); full control over scoring and on-disk persistence. | Requires writing ~100 lines of clean Python instead of calling a framework. |
| `ChromaDB` / `Qdrant` (local) | Built-in metadata filtering and storage engine. | Extra dependency weight; less transparent for learning/defense; overkill for ~60k chunks. |

## Decision
**Custom Python using `rank-bm25`, `FAISS` (`IndexFlatIP`), and Reciprocal Rank Fusion (`k=60`).**
- Exact inner-product search over L2-normalized vectors guarantees zero approximation loss and runs in milliseconds for 100–120 books.
- Sparse + Dense + RRF gives strong coverage of both exact character/place names and paraphrased literary queries.
