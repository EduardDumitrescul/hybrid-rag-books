# ADR-007: Dataset Curation & Famous vs. Little-Known Split

- **Status:** Accepted

## Context
The IRTM 2026–2027 benchmark requires **at least 100 public-domain books**, each **100–400 pages**, explicitly split into **famous** (likely seen in LLM pretraining) and **little-known** groups, with a defensible and reproducible selection method.

## Options Considered & Trade-offs

| Split Criterion | Pros | Cons |
|---|---|---|
| Manual curation | Easy to pick well-known classics and obscure titles. | Subjective, hard to defend or reproduce consistently. |
| **Gutendex `download_count` proxy** | Objective, reproducible via API, correlates with web prevalence and pretraining exposure. | Imperfect proxy (recent viral trends or older print-famous books can skew counts). |
| Zero-shot LLM memorization probe | Directly measures what the target model recalls. | Circular if used to define the benchmark split; model-dependent. |

## Decision
**Use the Gutendex API `download_count` proxy with length, format, and diversity filters**, and validate the split empirically in Results via the zero-shot memorization gap.

### Selection Rules
- **Source:** Gutendex API (`https://gutendex.com/books/`), filtered to English (`languages=en`) and public domain (`copyright=false`).
- **Format:** Prefer `text/plain; charset=utf-8`; fall back to `text/plain; charset=us-ascii` (strip Project Gutenberg headers/footers before measuring length).
- **Length filter:** `30,000 <= word_count <= 120,000`, corresponding to **100–400 pages** at **300 words/page** (`estimated_pages = round(word_count / 300)`).
- **Target size:** **120 books total** (**60 famous + 60 little-known**) — provides a 20-book buffer above the 100-book minimum.
- **Popularity bands:**
  - **Famous:** top-downloaded books (`download_count >= 20,000`).
  - **Little-known:** low-downloaded books (`download_count <= 500`), sampled from the same English public-domain pool (reflects baseline crawler/mirror traffic on Project Gutenberg while maintaining a ≥ 40× gap below `>= 20,000`).
- **Diversity & hygiene:** Cap **≤ 2 books per author** per group; exclude multi-work anthologies/compilations and non-prose reference texts where detected by title keywords.
- **Reproducibility:** Pin exact selections in `data/manifest.json` (`book_id`, `title`, `author`, `popularity_group`, `download_count`, `word_count`, `estimated_pages`, `source_url`, `sha256`). Raw text files remain gitignored under `books/`.

## Risks & Mitigations
- **Download count ≠ exact pretraining frequency:** Report the empirical **zero-shot accuracy gap** (famous vs. little-known) in Results to verify that the proxy separates memorized from unfamiliar books.
- **API rate limits / availability:** Fetch sequentially with polite delays and retry/backoff; once `data/manifest.json` is pinned, rebuilds verify checksums against downloaded files.
