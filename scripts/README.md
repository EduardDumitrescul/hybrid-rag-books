# Scripts

Utility scripts for building and maintaining benchmark artifacts.

## `fetch_books.py`

Fetches a balanced corpus of public-domain English books (`famous` via the Gutendex API, `little_known` via the Project Gutenberg catalog CSV), writes raw text files to `books/`, and records a deterministic SHA-256 manifest in `data/manifest.json`.

```bash
python scripts/fetch_books.py --famous 60 --little-known 60 --books-dir books/ --manifest-path data/manifest.json
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--famous` | `60` | Number of famous books (`download_count >= 20,000`) |
| `--little-known` | `60` | Number of little-known books (`download_count <= 500`) |
| `--books-dir` | `books/` | Output directory for downloaded book files |
| `--manifest-path` | `data/manifest.json` | Output path for the sorted corpus manifest |
