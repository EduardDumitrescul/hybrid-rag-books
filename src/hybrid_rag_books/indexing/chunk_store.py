"""Shared JSONL persistence for indexed Chunk metadata."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from hybrid_rag_books.chunking.base import Chunk

CHUNKS_FILENAME = "chunks.jsonl"


def save_chunks(chunks: Sequence[Chunk], index_dir: Path) -> Path:
    """Write chunks to a single shared JSONL file inside index_dir."""
    index_dir.mkdir(parents=True, exist_ok=True)
    out_path = index_dir / CHUNKS_FILENAME
    with out_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    return out_path


def load_chunks(index_dir: Path) -> list[Chunk]:
    """Stream chunks back from index_dir/chunks.jsonl."""
    in_path = index_dir / CHUNKS_FILENAME
    if not in_path.exists():
        raise FileNotFoundError(f"Chunks index file not found: {in_path}")
    with in_path.open("r", encoding="utf-8") as handle:
        return [Chunk(**json.loads(line)) for line in handle if line.strip()]
