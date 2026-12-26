# Experiment 04: Task 1 Question Answering (IR vs. Zero-Shot LLM vs. RAG)

- **Date:** 2026-12-26
- **Hardware:** Google Colab T4 (16 GB VRAM, `float16`)
- **LLM:** `Qwen/Qwen3-4B` (non-thinking default, `temperature = 0.0`, `82.4s` for 20 Zero-Shot questions)
- **Questions:** [`data/questions.json`](../../data/questions.json) (20 held-out Task 1 questions)
- **Raw Output:** `outputs/answers.json` (run *before* `τ = 0.5418` was wired into `pipeline.py`)

## Official Rubric Scores (Out of 20.0)

| Category | Count | **IR** (on-disk, no `τ`) | **IR** *(counterfactual w/ `τ = 0.5418`)* | **Zero-Shot `Qwen3-4B`** | **RAG `Qwen3-4B`** |
|---|---:|---:|---:|---:|---:|
| Famous answerable (`q01`–`q07`) | `7` | `5.2` | `5.2` | `4.0` | `3.2` |
| **Little-known answerable (`q08`–`q14`)** | `7` | **`6.0`** | **`6.0`** | **`0.0`** | **`4.2`** |
| On-topic unanswerable (`q15`–`q18`) | `4` | `0.8` | `3.2` | `1.0` | **`4.0`** |
| General unrelated (`q19`–`q20`) | `2` | `0.0` | **`2.0`** | `0.4` | **`2.0`** |
| **Total (20)** | **`20`** | **`12.0 / 20`** (`60.0%`) | **`16.4 / 20`** (`82.0%`) | **`5.4 / 20`** (`27.0%`) | **`13.4 / 20`** (`67.0%`) |

> **Audit & statistical honesty notes:**
> 1. `outputs/answers.json` was generated **before** `DEFAULT_ABSTENTION_THRESHOLD = 0.5418` was wired into `pipeline.py`, so `ir` returned `abstained: false` on 20/20 questions. A fresh Colab T4 re-run with `τ` and per-hit filtering is required to commit final Task 1 & Task 2 artifacts.
> 2. Strict citation auditing penalized **`q02` RAG** (`0.0`, fabricated citation `244:4:8` for Montague St), **`q04` IR & RAG** (`0.2`, retrieved/cited `Front Matter` instead of Chapter I), and **`q09` RAG** (`0.0`, misattributed T. E. Brown epigraph to *"breath of flowers"*).
> 3. **Sample size (`n = 20`):** Two-sided exact McNemar tests on `little_known` (`n = 7`) show wide overlapping CIs (`RAG 4/7` vs. `LLM 0/7`, `p = 0.125`). Treat Task 1 rubric scores as qualitative/exploratory alongside the well-powered `n = 120` dev retrieval evaluation (`Exp 03`).
> 4. **Premise-refutation note:** On `q15` (Sherlock Wi-Fi) and `q18` (Dorothy smartphone), Zero-Shot refuted the anachronism rather than hallucinating; under lenient premise-refutation credit, LLM rises to `7.4 / 20`.
