# Evaluation Datasets & Generation Methodology

**hybrid-rag-books** maintains two strictly separated question sets over the 120-book corpus (`data/manifest.json`, `34,230` chunks after `_CHAPTER_RE` cleanup; `34,364` on pre-cleanup index):

| Dataset | Purpose | Total | Answerable (Famous / Little-Known) | On-Topic Unanswerable | General Unrelated |
|---|---|---:|---:|---:|---:|
| [`data/questions.json`](../data/questions.json) | **Held-out Task 1 test set** (final reporting only) | `20` | `14` (`7` / `7`) | `4` | `2` |
| [`data/dev_questions.json`](../data/dev_questions.json) | **Dev & abstention-calibration set** (threshold `τ` tuning, ablations) | `150` | `120` (`60` / `60`, 1 per book) | `20` | `10` |

> **No test leakage:** Threshold calibration (`τ`), prompt tuning, and retrieval ablations are developed on `data/dev_questions.json`. `data/questions.json` is reserved for final Task 1 evaluation.

## Schema

Each file is a JSON array of objects with the following fields:

```json
{
  "id": "d001",
  "kind": "answerable",
  "group": "famous",
  "target_book": "16",
  "target_chunk": "16:5:5",
  "question": "How does John figure out whether the warriors camped across the river are preparing for battle?",
  "reference_answer": "John determines that they are on the war-path by observing the way the smoke curls from their camp across the Mysterious River."
}
```

- `kind`: `"answerable"` | `"on_topic_unanswerable"` | `"general_unrelated"`
- `group`: `"famous"` | `"little_known"` | `null` (for unanswerable/unrelated items)
- `target_book` / `target_chunk`: ground-truth Project Gutenberg book ID and chunk ID (`<book_id>:<chapter_idx>:<chunk_idx>`), or `null` when unanswerable.

## Generation Methodology

### 1. Held-Out Test Set (`data/questions.json`, 20 items)

- **Answerable (14):** Manually curated and balanced across `famous` (`7`) and `little_known` (`7`) books from `data/manifest.json`. Both groups contain an explicit **paraphrase query** (`q03` for famous, `q14` for little-known) with book titles removed from the query text so lexical difficulty is symmetric across groups.
- **On-topic unanswerable (4):** Plausible book-domain questions referencing facts not present in the corpus (e.g., anachronistic or absent details).
- **General unrelated (2):** Out-of-scope world-knowledge questions that must be refused without citing the corpus.

### 2. Paraphrased Dev Set (`data/dev_questions.json`, 150 items)

The dev set contains **120 paraphrased answerable questions (1 per book across the full corpus)** plus 30 negative examples:

- **Model & orchestration:** Generated using **6 parallel LLM subagents running `Gemini 4 Hydrogen (High)` (`gemini-4-hydrogen-tiered-high`)**, orchestrated by `Gemini Helium (Medium)` (`gemini-helium-medium`). Each subagent processed a disjoint batch of 20 books (`famous` 1–20, 21–40, 41–60; `little_known` 1–20, 21–40, 41–60) with candidate passages sampled from `data/cache/chunks.jsonl`.
- **Prompting constraints:**
  1. Write **human-style, paraphrased questions** grounded strictly in the target chunk.
  2. **Zero verbatim phrase copying** (avoid 4+ consecutive words from the source chunk).
  3. **No book-title or author-name leaks** in the question text.
  4. Provide a concise, faithful `reference_answer` derived from the passage.
- **Negative examples (30):** `20` **period-plausible `on_topic_unanswerable`** questions asking for realistic absent facts (e.g., *"What was the maiden name of Elizabeth Bennet's maternal grandmother?"*, *"What was the exact weight in pounds of the bronze Burke and Wills monument in Melbourne?"*) and `10` `general_unrelated` world-knowledge questions (e.g., *"What is the chemical symbol for gold?"*) for abstention threshold calibration.

## Automated Quality Audit (`data/dev_questions.json`)

Every merged entry was verified programmatically against `data/manifest.json` and `data/cache/chunks.jsonl`:

| Check | Result |
|---|---|
| Unique sequential IDs (`d001`–`d150`) | **`150 / 150`** |
| Unique `target_book` coverage | **`120 / 120`** (`60` famous, `60` little-known) |
| Missing `target_book` or `target_chunk` | **`0`** |
| `target_chunk` → `target_book` mismatches | **`0`** |
| 4-gram verbatim overlap vs. `target_chunk` | **`1`** unavoidable proper noun (`Schering A.G.'s`) |
| Title-substring leaks (`len >= 6`) | **`1`** protagonist name (`Pippin`, book `40176`) |

## Limitations & Bias Notes

- **LLM-generated vs. human-written:** The 120 paraphrased dev questions are LLM-authored offline (`Gemini 4 Hydrogen (High)`) rather than crowd-sourced human queries. Gemini was used strictly as an offline authoring aid — the runtime solution pipeline uses **only open-weight Qwen3 models**. While automated checks confirm low lexical overlap (`BM25 Book Hit@3 = 0.767`, slightly harder than the `0.857` test-set baseline), stylistic phrasing may still differ from real user questions.
- **Hard negative design:** Both dev (`d121`–`d140`) and test (`q15`–`q18`) `on_topic_unanswerable` sets use period-plausible absent facts (zero modern/anachronistic probes) so abstention metrics test genuine grounded refusal rather than era-mismatch shortcuts.
- **Single chunk per book in dev:** Each book has one target question in `data/dev_questions.json`, so per-book variance is high even though corpus-level averages (`n = 120`) are well-behaved.

## Task 2 Cross-Book Chapter Outline (`data/outline.json`)

For cross-book chapter generation, [`data/outline.json`](../data/outline.json) defines a **6-paragraph (~1-page)** outline pairing two 19th-century sea-voyage narratives with a **100× popularity gap**:

| Role | Book ID | Title | Author | 30-Day Downloads |
|---|---:|---|---|---:|
| **Famous** | `120` | *Treasure Island* | Robert Louis Stevenson | `31,688` |
| **Little-known** | `40010` | *Summer Cruising in the South Seas* | Charles Warren Stoddard | `317` |

- **Schema:** `{"title": str, "books": [book_id_1, book_id_2], "book_titles": [title_1, title_2], "outline": [line_1, ..., line_6]}`.
- **Why this pair:** Both share core imagery (sailing vessels, unfamiliar islands, shipboard tension, isolation, and returning home), making it natural to synthesize both sources into one cohesive narrative chapter while testing whether RAG retrieves from both famous and obscure texts.
- **Retrieval motivation:** An unfiltered BM25 check across all 120 books surfaces `40010` in the top-5 on paragraphs 2–4, while unrelated maritime/travel books (`40104`, `40019`, `78020`, `84`) crowd out `120` — motivating explicit dual-book balanced retrieval (`~50/50`) for Task 2 generation.

