# Experiment Log

Reproducible experiments executed incrementally throughout **hybrid-rag-books**. For dataset schemas, generation models, and quality audits, see [`docs/datasets.md`](../datasets.md).

| ID | Experiment | Benchmark | Hardware | Key Result | Raw Output |
|---|---|---|---|---|---|
| [01](exp01_bm25_baseline.md) | BM25-only baseline (verified, title-free) | `data/questions.json` (20) | CPU | Book Hit@3 = `0.857` (12/14), MRR@10 = `0.795`; famous `5/7`, little-known `7/7`; scores overlap (`24.05` vs `37.84`) | `outputs/experiments/exp01_bm25_baseline.json` |
| [02](exp02_bm25_dev100.md) | BM25-only paraphrased dev baseline | `data/dev_questions.json` (150) | CPU | Book Hit@3 = `0.767` (92/120), Chunk Hit@3 = `0.508` (61/120), Book MRR@10 = `0.747`; famous `0.700` vs little-known `0.833`; scores overlap (`22.60` vs `45.15`) | `outputs/experiments/exp02_bm25_dev_paraphrased.json` |
| [03](exp03_hybrid_reranker_dev.md) | Hybrid (BM25 + Dense + RRF) + Reranker | `data/dev_questions.json` (150) | Colab T4 | **Book Hit@3 = `0.983`**, **MRR@10 = `0.969`**; `τ = 0.5418` (**Abstention F1 = `0.949`**, P=`0.966`, R=`0.933`) | `outputs/experiments/exp03_hybrid_reranker_dev.json` |
| [04](exp04_task1_qa.md) | Task 1 QA & Task 2 Chapter (Final Run) | `data/questions.json` (20) & `outline.json` | Colab T4 | **IR `17.4/20`**, **RAG `15.2/20`**, **LLM `5.4/20`**; `little_known`: IR **`7/7`**, RAG **`6/7`**, LLM **`0/7`** (`p=0.031`); RAG Task 2 **`6/6` unique, `0` truncated** | `outputs/experiments/exp04_task1_scoring.json` |
