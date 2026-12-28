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
    R --> C["Chunker (34,230 Chunks)"]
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
| Reading & chapter detection | 101/120 multi-chapter (2,686 chapters) | `1.1s`* | 48.5 MB JSONL* |
| Sliding-window chunking (`320 / 60`) | 34,230 chunks | `2.8s`* | 63 MB JSONL* |
| Sparse BM25 index | 34,230 chunks | `2.95s` build* | `204–237 ms` / query* |
| Dense exact cosine (NumPy) | 34,230 × 1024 `float32` | `25m 31s` (T4) | `2.3 ms` / query (`~140 MB`) |

*\*Local CPU sizes/timings were measured on the initial 34,364-chunk cache prior to `_CHAPTER_RE` cleanup (`34,230` chunks on the final Colab T4 index).*

## Results

Measured on **Google Colab T4 (16 GB VRAM, `float16`)** over the 120-book corpus (`34,230` chunks after `_CHAPTER_RE` cleanup; `34,364` on pre-cleanup index). Full experiment logs: [docs/experiments/README.md](docs/experiments/README.md).

### Task 1 — Question Answering Scores (`data/questions.json`, 20 Questions)

| Category | IR (`τ = 0.5418`) | Zero-Shot `Qwen3-4B` | RAG `Qwen3-4B` |
|---|---:|---:|---:|
| Answerable (14) | **`12.2`** | `4.0` | `9.2` |
| On topic, not in books (4) | `3.2` | `1.0` | **`4.0`** |
| General, unrelated (2) | **`2.0`** | `0.4` | **`2.0`** |
| **Total (20)** | **`17.4 / 20`** (`87.0%`) | **`5.4 / 20`** (`27.0%`) | **`15.2 / 20`** (`76.0%`) |

### Famous vs. Little-Known Breakdown (Answerable)

| Group | IR (`τ = 0.5418`) | Zero-Shot `Qwen3-4B` | RAG `Qwen3-4B` |
|---|---:|---:|---:|
| Famous (7) | **`5.2`** | `4.0` | `3.2` |
| Little-known (7) | **`7.0`** | **`0.0`** | **`6.0`** *(McNemar `p = 0.031`; all-14 `p = 0.267`, IR vs. RAG `p = 0.625`)* |

### Dev-Set Retrieval Comparison (`data/dev_questions.json`, 150 Questions)

| System | Book Hit@3 | Book MRR@10 | Abstention F1 |
|---|---:|---:|---:|
| BM25 only (Exp 02) | `0.767` | `0.747` | *uncalibratable* |
| Hybrid + `Qwen3-Reranker-0.6B` (Exp 03) | **`0.983`** | **`0.969`** | **`0.873`** (`τ = 0.5583`*) |

*\*Task 1 ran with live default `τ = 0.5418`; re-calibrated hard-negative dev `τ = 0.5583` yields identical Task 1 totals.*

### Task 2 — Cross-Book Chapter (`data/outline.json`, `244` × `39993`)

| System | Content Paras | Words | Book Balance (`244` : `39993`) | Mid-Sentence Endings |
|---|---:|---:|---:|---:|
| IR *(decoupled `τ`)* | `5 / 6` *(P3 `"not found"`)* | `1,329` | `4 : 1` | `3` *(P1, P2, P4; P6 is TOC)* |
| Zero-Shot `Qwen3-4B` | **`6 / 6`** | `549` | — | **`0`** |
| RAG `Qwen3-4B` *(decoupled `τ`)* | **`6 / 6`** | `716` | **`16 : 4`** *(5/6 grounded; 2/6 both)* | **`0`** |
