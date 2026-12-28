# Experiment 04: Task 1 Question Answering & Task 2 Chapter Generation (Final Run)

- **Date:** 2026-12-28 (fresh hard-negative run)
- **Hardware:** Google Colab T4 (16 GB VRAM, `float16`)
- **Corpus:** 120 books (`34,230` chunks, `2,686` chapters, `0` bogus `'I <lower>'` headings)
- **LLM:** `Qwen/Qwen3-4B` (non-thinking default, `temperature_qa = 0.0`)
- **Abstention Gate:** **`τ = 0.5418`** live default with per-hit `score >= τ` filtering (`0` violations across both JSON outputs; Task 1 totals are identical under the new dev optimum `τ = 0.5583`)
- **Raw Outputs:** `outputs/answers.json`, `outputs/chapter.json`, `outputs/experiments/exp04_task1_scoring.json`

## Task 1 — Official Rubric Scores (`data/questions.json`, Out of 20.0)

| Category | Count | **IR** (`τ = 0.5418`) | **Zero-Shot `Qwen3-4B`** | **RAG `Qwen3-4B`** |
|---|---:|---:|---:|---:|
| Famous answerable (`q01`–`q07`) | `7` | **`5.2`** | `4.0` | `3.2` |
| **Little-known answerable (`q08`–`q14`)** | `7` | **`7.0`** | **`0.0`** | **`6.0`** |
| On-topic unanswerable (`q15`–`q18`) | `4` | `3.2` | `1.0` | **`4.0`** |
| General unrelated (`q19`–`q20`) | `2` | **`2.0`** | `0.4` | **`2.0`** |
| **Total (20)** | **`20`** | **`17.4 / 20`** (`87.0%`) | **`5.4 / 20`** (`27.0%`) | **`15.2 / 20`** (`76.0%`) |

## Task 2 — Cross-Book Chapter Summary (`data/outline.json`, `120` × `40010`)

| System | Paragraphs | Unique Paras | Words | Book Balance (`120` : `40010`) | Duplicate Chunks | Mid-Sentence Endings | **Manual Rubric (1–5): Faith. / Outl. / Fluen.** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **IR** (`τ = 0.5418`) | `6` | `5` *(P5 & P6 `"not found"`)* | `1,220` | **`2 : 2`** | **`0`** | `3` *(P2–P4; P5–P6 abstained)* | **`5.0`** / `2.5` / `1.5` (`3.00`) |
| **Zero-Shot `Qwen3-4B`** | `6` | **`6`** | `590` | — | — | **`0`** | `2.5` / `4.5` / **`4.5`** (`3.83`) |
| **RAG `Qwen3-4B`** | `6` | **`6`** | `713` | **`6 : 7`** *(P5 & P6 `citations: []`)* | `2` *(repeats of `120:7:6`)* | **`0`** | `3.8` / **`4.7`** / **`4.5`** (**`4.33`**) |

## Key Findings & Honest Limitations

1. **`little_known` books (`n = 7`):** Zero-Shot scored **`0.0 / 7`**, while RAG scored **`6.0 / 7`** (two-sided exact McNemar **`p = 0.031`**) and IR scored **`7.0 / 7`**. On broader comparisons, differences are *not* statistically significant at `n = 20`: `Answerable (14)` RAG vs. LLM `p = 0.267`, `All 20` IR vs. RAG `p = 0.625` (`All 20` RAG vs. LLM `p = 0.031` reflects Zero-Shot's prompt asymmetry on `q15`–`q20`).
2. **Cleaned chaptering improved both `q09` and `q12`:** `q09` retrieved `39993:1:0` (`CHAPTER I`, `0.9795` → Francis Bacon), and `q12` retrieved `40002:0:78` (`Front Matter`, `0.9964` → Jackson dies verbatim; all 3 retrieved chunks on `q12` exceeded `τ`, so the gain came from cleaner chunk boundaries rather than threshold filtering). `q10` remained an RAG over-abstention despite `39995:2:0` (`0.9421`) passing `τ`.
3. **Perfect RAG abstention under period-plausible hard negatives (`6.0 / 6`, `100%`):** Zero hallucinations on any unanswerable or general-unrelated query. On `q15`, `q16`, and `q18`, Zero-Shot confidently fabricated *"Buddy"*, *"1883"*, and *"Finney School"* (refusing only `q17`), while IR had a single distractor leak on `q18` (`55:23:4`, `0.8459 > τ`) that RAG caught and refused cleanly.
4. **Task 2 qualitative honesty:** Raising `max_new_tokens_chapter = 512` and adding anti-copying rules eliminated all truncations (`0/6`) and duplicate paragraphs (`6/6` unique) for both `llm` and `rag`. However, **`RAG P5 & P6` had `citations: []`** (33% ungrounded fallback when no chunk cleared `τ`), `120:7:6` repeated across P1/P2/P4, and `RAG P3–P4` embellished unsupported imagery (e.g., *"garments woven from seaweed"*, *"mangroves"*), while `LLM P1` successfully referenced both titles and *Captain Flint* thanks to `book_titles`.
5. **Known reporting gaps:** No 4-way Exp 03 ablation (`BM25` / `Dense` / `RRF` / `+Reranker`), no per-question Exp 03 JSON log, and no persisted wall-clock runtimes for `index`/`questions`/`chapter` in JSON.
