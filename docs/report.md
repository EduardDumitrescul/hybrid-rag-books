# Retrieval Grounding Over Memorization: Benchmarking IR, Zero-Shot, and Hybrid RAG Across Famous and Little-Known Books

**Course:** Information Retrieval & Text Mining (IRTM 2026–2027)  
**Author:** Eduard Valentin Dumitrescul (Group 512, University of Bucharest)  
**Deliverables:** [Compiled ACL-Style Report (PDF)](report/main.pdf) · [LaTeX Source](report/main.tex) · [Presentation Deck (PPTX)](presentation.pptx)  
**Repository:** `hybrid-rag-books`

---

## Abstract

Open-weight language models under 4B parameters memorize plots and trivia from famous novels while hallucinating confidently on obscure books. We build **hybrid-rag-books**, a modular, open-weight benchmark comparing three systems over **120 public-domain Project Gutenberg books** (`60 famous`, `60 little-known`; `34,230` overlapping chunks): (1) a verbatim **IR system** (`BM25 + dense cosine + RRF + Qwen3-Reranker-0.6B`), (2) a **Zero-Shot LLM** (`Qwen/Qwen3-4B`), and (3) a **RAG system** pairing the exact same `Qwen3-4B` with retrieved passages, citations, and calibrated abstention (live default `τ = 0.5418`; hard-negative dev re-calibration `τ = 0.5583` yields identical Task 1 totals). On the held-out 20-question Task 1 rubric, Zero-Shot collapses to **`0.0 / 7`** on little-known books, whereas RAG reaches **`6.0 / 7`** (two-sided exact McNemar **`p = 0.031`**) and achieves **`6.0 / 6`** (`100%`) abstention/refusal on unanswerable and general-unrelated queries (`15.2 / 20` total vs. `5.4 / 20` Zero-Shot and `17.4 / 20` IR). On the 150-question paraphrased dev set, Hybrid + Reranker lifts book-level retrieval from `0.767` → **`0.983` Hit@3** and `0.747` → **`0.969` MRR@10** (`Abstention F1 = 0.873` on period-plausible hard negatives).

---

## 1. Introduction & Motivation

Parametric memory in small language models is sharply skewed toward high-frequency web entities (Mallen et al., 2023). For literary corpora, a `4B` model can often recall canonical works (*Frankenstein*, *Sherlock Holmes*) without external access, yet fabricates plausible-sounding falsehoods about obscure works. This project isolates that gap by comparing **IR**, **Zero-Shot LLM**, and **RAG** under identical open-weight, free-tier constraints (Google Colab T4, `16 GB VRAM`, LLM ≤ `4B` total parameters).

Our core research questions are:
1. **Retrieval quality under paraphrase:** How much does dense + RRF + cross-encoder reranking improve over lexical BM25 across famous and little-known books?
2. **Memorization vs. grounding (Task 1):** How sharply do Zero-Shot and RAG diverge on famous vs. little-known books and on abstention/refusal?
3. **Cross-book synthesis (Task 2):** Can balanced dual-book retrieval (`~50/50`) generate coherent, non-truncated chapters blending one famous and one little-known book?

---

## 2. Corpus & Evaluation Design

### 2.1 Corpus Curation (120 Books)
We curated 120 English public-domain books (`100–400` estimated pages at `300` words/page, ≤ `2` books/author/group, SHA-256 manifest in `data/manifest.json`) with a **≥ 40× popularity gap**:

| Group | Books | 30-Day Downloads | Words | Est. Pages |
|---|---:|---:|---:|---:|
| `famous` | `60` | `24,659–182,729` | `32,119–118,860` | `107–396` |
| `little_known` | `60` | `183–499` | `30,487–119,633` | `102–399` |

After stripping Project Gutenberg boilerplate, `GutenbergTextReader` detected **`2,686` chapters** (`101 / 120` multi-chapter books; `0` bogus first-person `"I <lower>"` splits after regex hardening). `SlidingWindowChunker` (`320` words, `60` overlap) produced **`34,230` chunks** carrying `(book_id, chapter, chunk_id, start_char, end_char)` provenance.

### 2.2 Strict Dev / Test Split
- **Dev & calibration set (`data/dev_questions.json`, 150 items):** `120` paraphrased answerable questions (1 per book, `60` famous / `60` little-known), `20` on-topic unanswerable, and `10` general unrelated. Answerable items were drafted offline with `Gemini 4 Hydrogen (High)` under strict anti-leakage rules (`0` missing chunks, `1` unavoidable proper-noun 4-gram overlap, `1` protagonist-name title hit). The runtime solution pipeline uses **only open-weight Qwen3 models**.
- **Held-out Task 1 test set (`data/questions.json`, 20 items):** `14` answerable (`7` famous, `7` little-known; each includes `1` paraphrase query with titles stripped), `4` on-topic unanswerable, and `2` general unrelated. Graded under the course rubric (`1.0` = correct + citation / refusal; `0.2` = wrong passage / general without ref; `0.0` = hallucination / cites books on general).
- **Task 2 outline (`data/outline.json`):** A 6-paragraph cross-genre outline pairing **`244` (*A Study in Scarlet*, `37,075` dl)** and **`39993` (*Gardening for Little Girls*, `306` dl)** — a **121× popularity gap**.

---

## 3. System Architecture

```mermaid
flowchart LR
    Q["Query / Outline Line"] --> SP["BM25Index (top-30)"]
    Q --> DE["DenseIndex: Qwen3-Emb-0.6B (top-30)"]
    SP --> RRF["RRF Fusion (k=60, top-30)"]
    DE --> RRF
    RRF --> RR["Qwen3-Reranker-0.6B ([0, 1])"]
    RR --> G{"Per-hit >= tau (0.5418)?"}
    G -- "No" --> AB["Abstained (not found)"]
    G -- "Yes" --> SYS["IR / RAG (Qwen3-4B)"]
    Q --> ZS["Zero-Shot (Qwen3-4B)"]
```

- **Sparse + Dense + Fusion:** `rank-bm25` (`BM25Okapi`; Robertson & Zaragoza, 2009) paired with exact L2-normalized NumPy cosine search (`float32`, mathematically equivalent to `FAISS IndexFlatIP`, `2.3 ms` on `34k × 1024`) over `Qwen/Qwen3-Embedding-0.6B` (Zhang et al., 2025; last-token pooling for causal attention, `fp16` on T4). Ranks are combined via **Reciprocal Rank Fusion** (`k = 60`; Cormack et al., 2009).
- **Reranking & Calibrated Gate:** `Qwen/Qwen3-Reranker-0.6B` (Zhang et al., 2025) scores each `(instruction, query, chunk)` pair using `log_softmax` (exponentiated) over the final token's `"no"`/`"yes"` logits with `logits_to_keep=1` (cutting peak T4 activation memory from `~2.44 GB` to `~2.4 MB`). Threshold **`τ = 0.5418`** (live default; `0.5583` on hard-negative dev sweep) is selected on `data/dev_questions.json` by maximizing binary abstention F1, and applied **per hit** alongside LLM self-abstention (Lewis et al., 2020; Asai et al., 2023) so low-scoring distractors are excluded before generation.
- **Shared Generator:** `Qwen/Qwen3-4B` (Qwen Team, 2025; strictly `4.0B` total parameters, Apache 2.0, ungated; non-thinking mode via empty `<think>\n\n</think>\n\n`, `temperature = 0.0` for QA, `0.7` and `max_new_tokens = 512` for Task 2).
- **Task 2 Dual-Book Balancing:** `DualBookRetriever` filters hits to `("244", "39993")`, targets round-robin `~50/50` interleaving when both books have candidates, uses a decoupled non-abstaining view (`HybridRetriever.with_abstention_threshold(None)`) so Task 1's strict QA gate does not reject single-genre passages, and tracks `seen_chunk_ids` + `book_counts` in `IRSystem` to prevent repeated excerpts.

---

## 4. Results & Analysis

### 4.1 Dev-Set Retrieval (Experiment 03, `n = 150`)

| System | Book Hit@3 | Book MRR@10 | Chunk Hit@3 | Abstention P / R / F1 |
|---|---:|---:|---:|---:|
| BM25 only (Exp 02) | `0.7667` (92/120) | `0.7474` | `0.5083` (61/120) | *uncalibratable* (`22.60` vs. `45.15`) |
| **Hybrid + `Qwen3-Reranker-0.6B` (Exp 03)** | **`0.9833`** (118/120) | **`0.9694`** | `0.6250`* (75/120) | **`0.9600 / 0.8000 / 0.8727`** |

*\*Chapter cleanup (`_CHAPTER_RE`) shifted chunk IDs on several books after dev IDs were assigned (pre-cleanup exact Chunk Hit@3 was `0.9083`, `+0.4000` over BM25). Book-level metrics are unaffected by chapter re-indexing.*

![Dev-Set Retrieval Comparison](figures/fig1_dev_retrieval.png)

Raw BM25 scores overlapped severely between answerable (`min = 22.60`) and unanswerable (`max = 45.15`) queries, whereas bounded `[0, 1]` reranker probabilities enabled a sharp gate (**`τ = 0.5583`** on period-plausible dev hard negatives, `0.5418` live default; Task 1 totals are identical under both — only `q13`'s rank-#2 hit `40003:16:6` at `0.5448` drops while rank-#1 `40003:13:0` at `0.9986` is retained). Notably, BM25 alone retrieved `little_known` books better than `famous` books (`0.833` vs. `0.700` Book Hit@3), likely due to higher IDF specificity of niche vocabulary.

### 4.2 Task 1 — Question Answering (`data/questions.json`, Out of 20.0)

| Category | Count | **IR** (`τ = 0.5418`) | **Zero-Shot `Qwen3-4B`** | **RAG `Qwen3-4B`** |
|---|---:|---:|---:|---:|
| Famous answerable (`q01`–`q07`) | `7` | **`5.2`** | `4.0` | `3.2` |
| **Little-known answerable (`q08`–`q14`)** | `7` | **`7.0`** | **`0.0`** | **`6.0`** |
| On-topic unanswerable (`q15`–`q18`) | `4` | `3.2` | `1.0` | **`4.0`** |
| General unrelated (`q19`–`q20`) | `2` | **`2.0`** | `0.4` | **`2.0`** |
| **Total (20)** | **`20`** | **`17.4 / 20`** (`87.0%`) | **`5.4 / 20`** (`27.0%`) | **`15.2 / 20`** (`76.0%`) |

![Task 1 QA Scores by Category](figures/fig2_task1_scores.png)

![Task 1 Reranker Gate Separation](figures/fig3_reranker_abstention.png)

- **Memorization vs. grounding:** Zero-Shot hallucinated confidently on **all 7 little-known books (`0.0 / 7`)** — e.g., mistaking *The Flower of Forgiveness* (`q08`) for *The English Patient* and replacing *San Juan River* (`q14`) with *Salt Lake* — and fabricated 3 of 4 period-plausible hard negatives (*"Buddy"* for Holmes's dog on `q15`, *"1883"* for Dhurm Singh's birth on `q16`, and *"Finney School"* for Dorothy on `q18`). RAG jumped to **`6.0 / 7`** on little-known books (two-sided exact McNemar **`p = 0.031`**) with exact citations.
- **Abstention & refusal:** RAG achieved **`6.0 / 6` (`100%`)** across all period-plausible unanswerable and general-unrelated queries (vs. IR `5.2 / 6`, where only `q18` cleared `τ` at `0.8459` and RAG still refused cleanly; Zero-Shot `1.4 / 6`).
- **Retriever-vs.-reader bottleneck:** Why did IR (`17.4`) outscore RAG (`15.2`)? Under the rubric, IR earns `1.0` if *any* of 3 verbatim chunks contains the answer, whereas the `4B` reader must resolve coreference (`q07` Lord Henry vs. Basil Hallward), pick the right passage (`q02` Montague St vs. Baker St), and avoid over-abstaining (`q10` despite `39995:2:0` scoring `0.9421`). On broader slices at `n = 20`, differences are not statistically significant (`Answerable (14)` RAG vs. LLM `p = 0.267`; `All 20` IR vs. RAG `p = 0.625`).

### 4.3 Task 2 — Cross-Book Chapter Generation (`244` × `39993`)

| System | Content Paras | Words | Book Balance (`244` : `39993`) | Mid-Sent. | **Faith. / Outl. / Fluen.** *(1–5)* |
|---|---:|---:|---:|---:|---:|
| **IR** *(no `τ`)* | `5 / 6` *(P3 `"not found"`)* | `1,329` | `4 : 1` | `3` | `3.5` / `2.5` / `1.5` (`2.50`) |
| **Zero-Shot `Qwen3-4B`** | **`6 / 6`** | `549` | — | **`0`** | `2.5` / `4.5` / **`4.5`** (`3.83`) |
| **RAG `Qwen3-4B`** *(no `τ`)* | **`6 / 6`** | `716` | **`16 : 4`** *(5/6 grounded; 2/6 both)* | **`0`** | `4.0` / **`4.5`** / **`4.5`** (**`4.33`**) |

*Author manual rubric scores (1–5 scale, 0.5 increments) across P1–P6 for Faithfulness/Factuality, Outline Adherence, and Fluency/Coherence.* Pairing two completely unrelated genres — *A Study in Scarlet* (`244`, famous detective mystery) and *Gardening for Little Girls* (`39993`, little-known 1917 gardening manual; `121×` popularity gap) — first exposed a **cross-genre reranker bottleneck**: under Task 1's strict QA gate (`τ = 0.5418`), all `39993` chunks were rejected (`7 : 0` imbalance, `P3–P5` ungrounded). Decoupling Task 2 via `HybridRetriever.with_abstention_threshold(None)` (leaving Task 1 QA untouched) unlocked true cross-book synthesis (`16 : 4`, `5/6` grounded, `2/6` citing both books): in P2, RAG wove *"the ash of a Trichinopoly"* and stride-length deduction (`244:7:1`) with *"a layer of broken pottery to prevent root rot"* (`39993:1:3`), and in P6 cited the novel's actual *"poison in the pills"* (`244:10:7`). Zero-Shot produced fluent but generic uncited prose, while IR returned mid-sentence fragments (`3/6`) and a table-of-contents chunk (`244:1:0`) on P6.

---

## 5. Limitations & Conclusion

- **Evaluation limits:** (1) `data/dev_questions.json` was authored offline with Gemini rather than crowd-sourced humans; (2) the Task 1 rubric (`n = 20`) has low statistical power outside `little_known`; (3) front-matter Tables of Contents remain indexed (e.g., `244:1:0` in *A Study in Scarlet* packed *"Sherlock Holmes + Deduction + Lauriston Gardens Mystery"* into 47 words and scored `0.903` on Task 2 P6) — stripping TOC blocks during preprocessing is an immediate improvement; (4) a 4-way retrieval ablation (`BM25` vs. `Dense` vs. `RRF` vs. `+Reranker`) remains future work.
- **Conclusion:** Even a `4B` open-weight model grounded by **Hybrid RRF + `Qwen3-Reranker-0.6B`** closes the obscure-book memorization gap (`0.0 → 6.0 / 7`, `p = 0.031`) and delivers `100%` abstention on out-of-scope queries — while honest error analysis reveals that once retrieval reaches **`98.3%` Book Hit@3**, remaining errors stem primarily from **small-LLM reading, citation attribution, and over-abstention**.

---

## References

1. Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS 2020*.
2. Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389.
3. Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. *SIGIR 2009*.
4. Mallen, A., Asai, A., Zhong, V., Das, R., Khashabi, D., & Hajishirzi, H. (2023). When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories. *ACL 2023*.
5. Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2023). Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection. *arXiv:2310.11511*.
6. Qwen Team (2025). Qwen3 Technical Report. *arXiv:2505.09388*.
7. Zhang, Y., Li, M., Long, D., et al. (2025). Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models. *arXiv:2506.05176*.

---

## Appendix A: Reproducibility & CLI Commands

```bash
pip install -e ".[dev]"
python main.py index --books books/ --index index/
python main.py questions --input data/questions.json --output outputs/answers.json [--system ir|llm|rag]
python main.py chapter --input data/outline.json --output outputs/chapter.json [--system ir|llm|rag]
```

Full notebook: `notebooks/colab_runner.ipynb` · Tests: `pytest -q` (`254 passed`, `ruff` clean) · ADRs: `docs/adr/001`–`007`.

## Appendix B: Per-Question Task 1 Breakdown (`outputs/experiments/exp04_task1_scoring.json`)

| ID | Kind | Group | IR | LLM | RAG | Key Observation |
|---|---|---|---:|---:|---:|---|
| `q01` | answerable | famous | `0.0` | `1.0` | `0.0` | IR/RAG abstained (`< τ`); LLM knew Ingolstadt |
| `q02` | answerable | famous | `1.0` | `1.0` | `0.0` | RAG answered Montague St & cited `244:4:8` |
| `q03` | answerable | famous | `1.0` | `0.0` | `1.0` | Paraphrase: `84:10:0` (`0.9794`); LLM hallucinated |
| `q04` | answerable | famous | `0.2` | `1.0` | `0.2` | IR/RAG pulled Front Matter (`23:0:16`), not Ch. I |
| `q05` | answerable | famous | `1.0` | `0.0` | `1.0` | `35:1:0` (`0.9952`); LLM guessed gas lamps |
| `q06` | answerable | famous | `1.0` | `0.0` | `1.0` | `55:1:0` (`0.9904`); LLM invented cousin Nick |
| `q07` | answerable | famous | `1.0` | `1.0` | `0.0` | RAG misattributed portrait to Lord Henry |
| `q08` | answerable | little_known | `1.0` | `0.0` | `1.0` | `39987:1:0` (`0.9984`); LLM cited *English Patient* |
| `q09` | answerable | little_known | `1.0` | `0.0` | `1.0` | `39993:1:0` (`0.9795`); RAG nailed Francis Bacon |
| `q10` | answerable | little_known | `1.0` | `0.0` | `0.0` | `39995:2:0` (`0.9421`); RAG over-abstained |
| `q11` | answerable | little_known | `1.0` | `0.0` | `1.0` | `40001:1:0` (`0.9983`); RAG nailed Rangoon |
| `q12` | answerable | little_known | `1.0` | `0.0` | `1.0` | `40002:0:78` (`0.9964`); Jackson dies verbatim |
| `q13` | answerable | little_known | `1.0` | `0.0` | `1.0` | `40003:13:0` (`0.9986`); Collins & Russell |
| `q14` | answerable | little_known | `1.0` | `0.0` | `1.0` | Paraphrase: `39995:1:0` (`0.9990`); San Juan River |
| `q15` | on_topic_unans. | — | `1.0` | `0.0` | `1.0` | IR/RAG abstained; LLM fabricated *"Buddy"* |
| `q16` | on_topic_unans. | — | `1.0` | `0.0` | `1.0` | IR/RAG abstained; LLM fabricated *"1883"* |
| `q17` | on_topic_unans. | — | `1.0` | `1.0` | `1.0` | All 3 abstained / refused cleanly |
| `q18` | on_topic_unans. | — | `0.2` | `0.0` | `1.0` | IR `0.8459`; RAG refused; LLM fabricated *"Finney School"* |
| `q19` | general_unrel. | — | `1.0` | `0.2` | `1.0` | IR/RAG abstained; LLM answered `100°C` |
| `q20` | general_unrel. | — | `1.0` | `0.2` | `1.0` | IR/RAG abstained; LLM answered Argentina |

## Appendix C: System Prompts & Model Stack

- **LLM:** `Qwen/Qwen3-4B` (`temperature_qa = 0.0`, `temperature_chapter = 0.7`, `max_new_tokens_qa = 256`, `max_new_tokens_chapter = 512`, `enable_thinking = False`)
- **Embedder:** `Qwen/Qwen3-Embedding-0.6B` (`max_length = 512`, last-token pooling, L2-normalized `float32`)
- **Reranker:** `Qwen/Qwen3-Reranker-0.6B` (`max_length = 1024`, `logits_to_keep = 1`, `log_softmax` over `"no"`/`"yes"`)
- **Prompts:** Versioned verbatim in `src/hybrid_rag_books/generation/prompts.py`.
