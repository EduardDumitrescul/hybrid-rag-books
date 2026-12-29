# hybrid-rag-books

[![CI](https://github.com/EduardDumitrescul/hybrid-rag-books/actions/workflows/ci.yml/badge.svg)](https://github.com/EduardDumitrescul/hybrid-rag-books/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Open-Weight Qwen3](https://img.shields.io/badge/LLM-Qwen3--4B%20%28Apache%202.0%29-6E56CF)](https://huggingface.co/Qwen/Qwen3-4B)
[![Tests](https://img.shields.io/badge/tests-254%20passed-2EA043)](tests/)
[![Colab T4](https://img.shields.io/badge/Colab%20T4-41m%20end--to--end-F9AB00?logo=googlecolab&logoColor=white)](notebooks/colab_runner.ipynb)

**Modular Hybrid RAG & Grounding Benchmark** comparing verbatim **IR**, **Zero-Shot LLM (`Qwen3-4B`)**, and **Hybrid RAG (`Qwen3-4B`)** across **120 public-domain books** (60 high-download vs. 60 little-known) on free open-weight hardware (single Google Colab T4, 16 GB VRAM).

> **Deliverables & Quick Links**
> - **Research Report (PDF):** [`docs/report/main.pdf`](docs/report/main.pdf) *(ACL-style 4-page paper + References & Appendices A–C; LaTeX source in [`docs/report/main.tex`](docs/report/main.tex))*
> - **Presentation Deck:** [`docs/presentation.pptx`](docs/presentation.pptx) *(16-slide walkthrough + Q&A appendix)*
> - **Reproducible T4 Notebook:** [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) *(full fresh run in `41m 00s`)*
> - **Architecture & Experiments:** [ADRs (001–007)](docs/adr/README.md) · [Pipeline Map](docs/pipeline.md) · [Datasets](docs/datasets.md) · [Experiment Log](docs/experiments/README.md) · [Markdown Report](docs/report.md)

---

## Key Results at a Glance

| Benchmark Dimension | Result | Takeaway |
|---|---:|---|
| **Little-Known Book QA** *(7 held-out Qs)* | **`0.0` → `6.0 / 7`** | Grounding rescues a 4B model from total memorization collapse |
| **Unanswerable & General Refusal** *(6 Qs)* | **`6.0 / 6` (`100%`)** | Zero hallucinations on period-plausible hard negatives |
| **Dev Retrieval** *(150 paraphrased Qs)* | **`98.3%` Book Hit@3** | `+21.7 pts` over BM25 (`0.767` → `0.983`); `0.873` Abstention F1 |
| **Cross-Genre Chapter** *(244 × 39993, 121× gap)* | **`16 : 4` citations (`4.33 / 5`)** | Decoupling Task 2 from QA gate `τ` lifts balance from `7 : 0` → `16 : 4` |
| **Fresh Colab T4 Runtime** *(100% open-weight)* | **`41m 00s` total** | `25m 31s` index (≤ 60m), `3m 49s` QA (≤ 30m), `2m 24s` chapter (≤ 30m) |

---

## Motivation & Systems Compared

Small open-weight language models (≤ 4B parameters) memorize plots from canonical novels while hallucinating confidently on obscure books. This benchmark isolates **retrieval grounding vs. parametric memorization** by comparing three systems over the exact same **120-book corpus** (`2,686` chapters, `34,230` overlapping chunks):

1. **IR System** — Hybrid retrieval (`BM25 + Dense Cosine + RRF + Qwen3-Reranker-0.6B`) returning verbatim passages only, with a calibrated per-hit relevance gate (`τ = 0.5418`) that returns `"not found"` when no passage clears the threshold.
2. **Zero-Shot LLM** — `Qwen/Qwen3-4B` (strictly 4.0B parameters, Apache 2.0, non-thinking mode) answering without access to the books.
3. **RAG System** — The **exact same `Qwen3-4B`** grounded in retrieved passages with inline `(book_id, chapter, chunk_id)` citations and strict abstention.

---

## System Architecture

### Hybrid Retrieval, Reranking & Three-System Evaluation

```mermaid
flowchart LR
    Q["Query / Outline Line"] --> BM["BM25 Sparse<br/>(top-30)"]
    Q --> DN["Dense Cosine<br/>Qwen3-Emb-0.6B (top-30)"]
    BM --> RRF["Reciprocal Rank Fusion<br/>(k = 60, top-30)"]
    DN --> RRF
    RRF --> RR["Cross-Encoder Reranker<br/>Qwen3-Reranker-0.6B [0, 1]"]
    RR --> G{"Task 1 Gate<br/>score >= 0.5418?"}
    G -- "No" --> AB["Abstain<br/>('not found')"]
    G -- "Yes" --> IR["IR System<br/>(Top-3 Verbatim)"]
    G -- "Yes" --> RAG["RAG System<br/>(Qwen3-4B + Citations)"]
    RR -. "Task 2 (no gate)<br/>Dual-Book 50/50" .-> RAG
    Q --> ZS["Zero-Shot LLM<br/>(Qwen3-4B, No Retrieval)"]
```

### End-to-End Reproducible Pipeline (Measured on Colab T4, `41m 00s` Total)

```mermaid
flowchart LR
    S0["1. Setup<br/>7s"] --> S1["2. Fetch 120 Books<br/>3m 12s"]
    S1 --> S2["3. Parse, Chunk & Index<br/>25m 31s (<= 60m)"]
    S2 --> S3["4. Dev Eval & Sweep<br/>5m 57s (150 Qs)"]
    S3 --> S4["5. Task 1 QA<br/>3m 49s (<= 30m)"]
    S4 --> S5["6. Task 2 Chapter<br/>2m 24s (<= 30m)"]
```

---

## Visual Results

### 1. Standalone Retrieval & Abstention Calibration (`n = 150` Dev Set)

Hybrid RRF + `Qwen3-Reranker-0.6B` lifts book-level retrieval from `0.767` to **`0.983` Book Hit@3** (`118/120` books) and **`0.969` Book MRR@10**, while turning uncalibratable unbounded BM25 scores into bounded `[0, 1]` probabilities (`0.873` Abstention F1 on period-plausible hard negatives).

| System | Book Hit@3 | Book MRR@10 | Abstention F1 |
|---|---:|---:|---:|
| BM25 only (Exp 02) | `0.767` | `0.747` | *uncalibratable* |
| **Hybrid + `Qwen3-Reranker-0.6B` (Exp 03)** | **`0.983`** | **`0.969`** | **`0.873`** (`τ = 0.5583`*) |

*\*Task 1 ran with live default `τ = 0.5418`; re-calibrated hard-negative dev `τ = 0.5583` yields identical Task 1 totals.*

<p align="center">
  <img src="docs/figures/fig1_dev_retrieval.png" alt="Dev-Set Retrieval Comparison: BM25 vs. Hybrid + Reranker" width="82%">
</p>

### 2. Task 1 — Question Answering Across Famous vs. Little-Known Books (`n = 20`)

Zero-Shot `Qwen3-4B` collapses to **`0.0 / 7`** on little-known books and hallucinates on **13/20** questions overall (including 3/4 period-plausible hard negatives). RAG reaches **`6.0 / 7`** on little-known books and **`6.0 / 6` (`100%`)** refusal on unanswerable and general queries. IR leads overall (`17.4` vs. `15.2`) because verbatim top-3 passages cannot misread coreference, showing that once retrieval nears ceiling, remaining errors shift to 4B reading fidelity.

| Category | Count | IR (`τ = 0.5418`) | Zero-Shot `Qwen3-4B` | RAG `Qwen3-4B` |
|---|---:|---:|---:|---:|
| Famous answerable | `7` | **`5.2`** | `4.0` | `3.2` |
| **Little-known answerable** | `7` | **`7.0`** | **`0.0`** | **`6.0`** |
| On-topic unanswerable *(hard negatives)* | `4` | `3.2` | `1.0` | **`4.0`** |
| General unrelated | `2` | **`2.0`** | `0.4` | **`2.0`** |
| **Total** | **`20`** | **`17.4 / 20`** (`87.0%`) | **`5.4 / 20`** (`27.0%`) | **`15.2 / 20`** (`76.0%`) |

<p align="center">
  <img src="docs/figures/fig2_task1_scores.png" alt="Task 1 QA Scores by Category" width="49%">
  <img src="docs/figures/fig3_reranker_abstention.png" alt="Task 1 Pre-Threshold Reranker Scores vs. Abstention Gate" width="49%">
</p>

### 3. Task 2 — Cross-Genre Chapter Generation (*A Study in Scarlet* × *Gardening for Little Girls*)

Pairing two unrelated genres with a **121× popularity gap** (*A Study in Scarlet*, `37,075` dl vs. *Gardening for Little Girls*, `306` dl) initially exposed a cross-genre reranker bottleneck: under Task 1's strict QA gate (`τ = 0.5418`), every gardening passage was filtered out (`7 : 0` citation imbalance). Decoupling Task 2 retrieval (`HybridRetriever.with_abstention_threshold(None)`) lifted RAG to **`16 : 4` citations** (`5/6` grounded, `2/6` weaving both books) and the highest manual rubric score (**`4.33 / 5.0`**).

| System | Content Paras | Words | Book Citations (`244` : `39993`) | Rubric *(Faith. / Outl. / Fluen., 1–5)* |
|---|---:|---:|---:|---:|
| IR *(decoupled `τ`)* | `5 / 6`* | `1,329` | `4 : 1` | `3.5 / 2.5 / 1.5` (`2.50`) |
| Zero-Shot `Qwen3-4B` | **`6 / 6`** | `549` | — | `2.5 / 4.5 / 4.5` (`3.83`) |
| **RAG `Qwen3-4B` *(decoupled `τ`)*** | **`6 / 6`** | `716` | **`16 : 4`** *(5/6 grounded; 2/6 both)* | **`4.0 / 4.5 / 4.5` (`4.33`)** |

*\*IR P3 returned `"not found"` and 4/6 paragraphs had mid-sentence boundary cuts (P6 returned a Table of Contents excerpt).*

<p align="center">
  <img src="docs/figures/fig4_task2_balance.png" alt="Task 2 Cross-Genre Citation Balance Before vs. After Decoupling" width="75%">
</p>

---

## Key Engineering Highlights

- **Pluggable Protocol Architecture:** Clean interfaces (`BookReader`, `Chunker`, `Retriever`, `Generator`, `QASystem`) wired through a single config so embeddings, rerankers, or LLMs swap without touching pipeline logic ([ADR 001](docs/adr/001-modular-architecture.md), [ADR 006](docs/adr/006-pluggable-model-swapping.md)).
- **T4 Memory Optimization (`logits_to_keep=1`):** Slicing only the final token's logits during cross-encoder reranking cuts the final-layer logits tensor from `~2.44 GB` to `2.4 MB`, preventing OOM on 16 GB Colab T4 GPUs.
- **Exact NumPy Cosine Search:** L2-normalized `float32` matrix multiplication (`34,230 × 1024`, `~140 MB`) runs in `2.3 ms`/query—mathematically equivalent to `FAISS IndexFlatIP` with zero native C++ dependency risk ([ADR 005](docs/adr/005-sparse-fusion-and-index.md)).
- **Decoupled Task 2 Retrieval:** Non-abstaining view (`HybridRetriever.with_abstention_threshold(None)`) preserves Task 1's `100%` refusal gate while enabling cross-genre dual-book chapter synthesis.
- **Zero-Leakage Evaluation & CI:** Strict separation between the 150-question dev calibration set and the 20-question held-out test set, backed by **254 unit tests** (`pytest`) and `ruff` linting in [GitHub Actions CI](.github/workflows/ci.yml).

---

## Quickstart & CLI Contract

```bash
# Install editable package + dev/test tools
pip install -e ".[dev]"

# 1. Build sparse BM25 + dense Qwen3-Embedding-0.6B index
python main.py index --books books/ --index index/

# 2. Run Task 1 Question Answering (ir | llm | rag | all)
python main.py questions --input data/questions.json --output outputs/answers.json [--system ir|llm|rag]

# 3. Run Task 2 Cross-Book Chapter Generation
python main.py chapter --input data/outline.json --output outputs/chapter.json [--system ir|llm|rag]

# Run test suite and linter
pytest -q
ruff check src tests main.py
```

For a zero-setup GPU run, open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) in Google Colab (T4 runtime).

---

## Repository Structure

```text
hybrid-rag-books/
├── main.py                      # Unified CLI entrypoint (index, questions, chapter)
├── src/hybrid_rag_books/        # Modular package (fetching, reading, chunking, indexing, retrieval, generation, systems, evaluation)
├── data/                        # SHA-256 book manifest, 150-Q dev set, 20-Q test set, Task 2 outline
├── outputs/                     # Saved Colab T4 outputs (answers.json, chapter.json, exp03_summary.json)
├── notebooks/                   # End-to-end Google Colab T4 runner (colab_runner.ipynb)
├── docs/
│   ├── report/                  # ACL-style LaTeX report (main.pdf, main.tex, references.bib, Appendices A-C)
│   ├── presentation.pptx        # 16-slide presentation deck with speaker notes & Q&A backup
│   ├── figures/                 # High-resolution matplotlib result charts (fig1–fig4)
│   ├── adr/                     # Architecture Decision Records (ADRs 001–007)
│   └── experiments/             # Experiment logs (Exp 01–04)
└── tests/                       # 254 unit & contract tests
```

---

## Author

**Eduard Valentin Dumitrescul** · Group 512, University of Bucharest · IRTM 2026–2027
