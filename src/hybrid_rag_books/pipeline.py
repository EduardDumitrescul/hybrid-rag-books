"""End-to-end orchestration for indexing, Task 1 QA, and Task 2 chapter generation."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from hybrid_rag_books.chunking import SlidingWindowChunker
from hybrid_rag_books.generation.base import LLMClient
from hybrid_rag_books.generation.hf_llm import HuggingFaceLLMClient
from hybrid_rag_books.indexing import BM25Index, DenseIndex, Embedder, HuggingFaceEmbedder
from hybrid_rag_books.reading import GutenbergTextReader
from hybrid_rag_books.retrieval import HuggingFaceReranker, HybridRetriever, Reranker
from hybrid_rag_books.systems import BenchmarkSystem, IRSystem, RAGSystem, ZeroShotLLMSystem


def run_index(books_dir: Path, index_dir: Path, *, embedder: Embedder | None = None) -> int:
    """Read, chunk, and persist sparse and dense book indexes."""
    if not books_dir.exists():
        raise FileNotFoundError(f"Books directory not found: {books_dir}")
    book_paths = sorted(books_dir.glob("*.txt"))
    if not book_paths:
        raise ValueError(f"No .txt books found in: {books_dir}")

    start_time = time.perf_counter()
    print(f"Reading and chunking {len(book_paths)} books...", flush=True)
    reader = GutenbergTextReader()
    chunker = SlidingWindowChunker()
    chunks = [chunk for path in book_paths for chunk in chunker.chunk(reader.read(path.stem, path))]
    chunk_s = time.perf_counter() - start_time
    print(
        f"Chunked into {len(chunks)} passages ({chunk_s:.1f}s). Building BM25 index...",
        flush=True,
    )
    BM25Index(chunks).save(index_dir)

    active_embedder = embedder if embedder is not None else HuggingFaceEmbedder()
    print(f"Building dense index ({len(chunks)} chunks)...", flush=True)
    DenseIndex.from_chunks(chunks, active_embedder).save(index_dir)
    total_s = time.perf_counter() - start_time
    print(f"Saved sparse and dense indexes to {index_dir} ({total_s:.1f}s).", flush=True)
    return len(chunks)


def run_questions(
    input_path: Path,
    output_path: Path,
    systems: dict[str, BenchmarkSystem],
) -> None:
    """Run Task 1 question answering for each selected system and write JSON output."""
    payload = _load_json(input_path)
    if not isinstance(payload, list) or not all(
        isinstance(item, dict) and isinstance(item.get("question"), str) for item in payload
    ):
        raise ValueError("Questions input must be a JSON list of objects with a 'question' field.")
    results = {
        name: [asdict(system.answer_question(item["question"])) for item in payload]
        for name, system in systems.items()
    }
    _write_json(output_path, results)


def run_chapter(
    input_path: Path,
    output_path: Path,
    systems: dict[str, BenchmarkSystem],
) -> None:
    """Run Task 2 chapter generation for each selected system and write JSON output."""
    payload = _load_json(input_path)
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("title"), str)
        or not isinstance(payload.get("outline"), list)
    ):
        raise ValueError("Outline input must be a JSON object with 'title' and 'outline' fields.")
    # TODO(task2): Add dual-book balanced retrieval so both selected books stay ~50/50 represented.
    results = {
        name: asdict(system.write_chapter(payload["title"], payload["outline"]))
        for name, system in systems.items()
    }
    _write_json(output_path, results)


def build_systems(
    selected: Sequence[str],
    index_dir: Path,
    *,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    llm: LLMClient | None = None,
) -> dict[str, BenchmarkSystem]:
    """Instantiate the requested benchmark systems from persisted indexes and backends."""
    retriever = _maybe_build_retriever(selected, index_dir, embedder, reranker)
    if any(name in {"llm", "rag"} for name in selected) and llm is None:
        llm = HuggingFaceLLMClient()

    built: dict[str, BenchmarkSystem] = {}
    for name in selected:
        if name == "ir" and retriever is not None:
            built[name] = IRSystem(retriever)
        elif name == "llm" and llm is not None:
            built[name] = ZeroShotLLMSystem(llm)
        elif name == "rag" and retriever is not None and llm is not None:
            built[name] = RAGSystem(retriever, llm)
    return built


def _maybe_build_retriever(
    selected: Sequence[str],
    index_dir: Path,
    embedder: Embedder | None,
    reranker: Reranker | None,
) -> HybridRetriever | None:
    if not any(name in {"ir", "rag"} for name in selected):
        return None
    active_embedder = embedder if embedder is not None else HuggingFaceEmbedder()
    active_reranker = reranker if reranker is not None else HuggingFaceReranker()
    # TODO(calibration): Load calibrated abstention_threshold from config.
    return HybridRetriever(
        sparse=BM25Index.load(index_dir),
        dense=DenseIndex.load(index_dir),
        embedder=active_embedder,
        reranker=active_reranker,
    )


def _load_json(path: Path) -> object:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
