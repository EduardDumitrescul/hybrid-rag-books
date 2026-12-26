# Experiment Log

Reproducible experiments executed incrementally throughout **hybrid-rag-books**. For dataset schemas, generation models, and quality audits, see [`docs/datasets.md`](../datasets.md).

| ID | Experiment | Benchmark | Hardware | Key Result | Raw Output |
|---|---|---|---|---|---|
| [01](exp01_bm25_baseline.md) | BM25-only baseline (verified, title-free) | `data/questions.json` (20) | CPU | Book Hit@3 = `0.857` (12/14), MRR@10 = `0.795`; famous `5/7`, little-known `7/7`; scores overlap (`24.05` vs `37.84`) | `outputs/experiments/exp01_bm25_baseline.json` |
| [02](exp02_bm25_dev100.md) | BM25-only paraphrased dev baseline | `data/dev_questions.json` (150) | CPU | Book Hit@3 = `0.767` (92/120), Chunk Hit@3 = `0.508` (61/120), Book MRR@10 = `0.747`; famous `0.700` vs little-known `0.833`; scores overlap (`22.60` vs `45.15`) | `outputs/experiments/exp02_bm25_dev_paraphrased.json` |
