# hybrid-rag-books

Modular **Hybrid RAG & Grounding Benchmark** comparing three systems over 100+ public-domain books for the IRTM 2026–2027 project.

## Goal

Measure how much **retrieval grounding** improves factual accuracy, citation fidelity, and abstention over a **zero-shot open-weight LLM (≤ 4B)**—especially when contrasting **famous books** (likely memorized during pretraining) against **little-known books**.

The benchmark compares three systems over the exact same corpus:

1. **IR System** — retrieves and returns verbatim passages only (no generation), with a relevance threshold to return `"not found"` when no passage answers the query.
2. **Zero-Shot LLM** — an open-weight model (≤ 4B parameters) answering without access to the books.
3. **RAG System** — the **exact same LLM**, grounded in retrieved passages with citations and abstention.

## Requirements & Constraints

- **Dataset:** ≥ 100 public-domain books, each **100–400 pages**, split explicitly into **famous** and **little-known** groups (e.g., via Project Gutenberg / Gutendex download counts).
- **Model:** Open-weight LLM with **≤ 4B parameters**, shared between Zero-Shot and RAG.
- **Resources:** Free, open resources only (paid APIs and free tiers of paid APIs are disallowed).
- **Hardware & Time Limits (Google Colab T4 GPU):**
  - `index`: ≤ **60 min**
  - `questions`: ≤ **30 min**
  - `chapter`: ≤ **30 min**
- **Engineering:** Modular, explainable codebase with easily swappable models (LLMs, retrievers, rerankers).
- **Deliverables:** Code, Presentation, and a **≤ 4-page Research Report** (plus References and Appendices A–C).

## Tasks & Evaluation

### Task 1 — Question Answering (20 Questions)

| Question Kind | Count | 1 pt | 0.2 pts | 0 pts |
|---|---|---|---|---|
| Answerable from the books | 14 | Correct answer, citing book & passage | Answer/passage doesn't match question | Hallucinated answer |
| On topic, not in the books | 4 | Says books don't contain the answer | Returns something from the books | Unsupported answer |
| General, unrelated to the books | 2 | Says question is outside the books | Answers without a reference | Cites the books |

*IR scoring:* 1 point if a passage containing the answer appears in the **top 3 results**; must abstain (`"not found"`) below a calibrated threshold for the last two categories.

### Task 2 — Cross-Book Chapter Generation

- Select **1 famous** and **1 little-known** book.
- Draft a **~1-page chapter outline** (title + one line per paragraph) blending both books roughly equally while preserving known facts.
- Each system generates the chapter **paragraph by paragraph** using each outline line as its query.
- Graded on **faithfulness to the books**, **outline adherence**, and **fluency**.

## Setup & CLI Contract

```bash
pip install -e ".[dev]"

python main.py index --books books/ --index index/
python main.py questions --input data/questions.json --output outputs/answers.json [--system ir|llm|rag]
python main.py chapter --input data/outline.json --output outputs/chapter.json [--system ir|llm|rag]
```

## Architecture & Decisions

```mermaid
flowchart LR
    B["Book Corpus (120 Books)"] --> R["Reader (Boilerplate + Chapters)"]
    R --> C["Chunker (34,364 Chunks)"]
    C --> BM["BM25 Sparse Index"]
    C --> DN["Dense Cosine Index"]
    Q["Query / Outline Line"] --> BM
    Q --> DN
    BM --> RRF["Reciprocal Rank Fusion"]
    DN --> RRF
    RRF --> RR["Reranker & Gate"]
    RR --> IR["IR (Top-3 Passages)"]
    RR --> RAG["RAG (Qwen3-4B)"]
    Q --> ZS["Zero-Shot (Qwen3-4B)"]
```

- **Architecture Decision Records:** [docs/adr/README.md](docs/adr/README.md) (ADRs 001–007)
- **Data Flow & Checkpoints:** [docs/pipeline.md](docs/pipeline.md)
- **Evaluation Datasets & Task 2 Outline:** [docs/datasets.md](docs/datasets.md)
- **Experiment Log:** [docs/experiments/README.md](docs/experiments/README.md)
- **Google Colab T4 Runner:** [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb)

### Corpus & Baseline Snapshot

| Stage | Scale | Time | Size / Latency |
|---|---|---|---|
| Famous books (`>= 20,000` dl) | 60 books (107–396 pages) | — | 50.7 MB total (`books/`) |
| Little-known books (`<= 500` dl) | 60 books (102–399 pages) | — | included above |
| Reading & chapter detection | 106/120 multi-chapter (3,066 chapters) | `1.1s` | 48.5 MB JSONL |
| Sliding-window chunking (`320 / 60`) | 34,364 chunks | `2.8s` | 63 MB JSONL |
| Sparse BM25 index | 34,364 chunks | `3.4s` build | `~112 ms` / query |
| Dense exact cosine (NumPy) | 34,364 × 1024 `float32` | — | `2.3 ms` / query (`~140 MB`) |

## Results (TODO)

> Placeholder tables — to be populated after the full Google Colab T4 benchmark run.

### Task 1 — Question Answering Scores

| Category | IR | Zero-Shot LLM | RAG |
|---|---|---|---|
| Answerable (14) | TODO | TODO | TODO |
| On topic, not in books (4) | TODO | TODO | TODO |
| General, unrelated (2) | TODO | TODO | TODO |
| **Total (20)** | **TODO** | **TODO** | **TODO** |

### Famous vs. Little-Known Breakdown (Answerable)

| Group | IR | Zero-Shot LLM | RAG |
|---|---|---|---|
| Famous | TODO | TODO | TODO |
| Little-known | TODO | TODO | TODO |

### Task 2 — Chapter Generation & Colab T4 Runtimes

- **Chapter grades** (faithfulness, outline adherence, fluency): `TODO`
- **Ablations** (BM25 vs. Dense vs. Hybrid vs. Reranker, chunk size, threshold `τ`, prompts): `TODO`
- **Wall-clock runtimes (T4):** `index` `TODO` / `questions` `TODO` / `chapter` `TODO`
