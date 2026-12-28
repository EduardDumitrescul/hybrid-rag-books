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
from hybrid_rag_books.retrieval import (
    DualBookRetriever,
    HuggingFaceReranker,
    HybridRetriever,
    Reranker,
    Retriever,
)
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
    results: dict[str, list[dict[str, object]]] = {}
    total = len(payload)
    for name, system in systems.items():
        start = time.perf_counter()
        print(f"Running questions for system '{name}' ({total} items)...", flush=True)
        answers = []
        for idx, item in enumerate(payload, start=1):
            answers.append(asdict(system.answer_question(item["question"])))
            print(f"  [{name}] {idx}/{total}", flush=True)
        print(f"Finished '{name}' in {time.perf_counter() - start:.1f}s.", flush=True)
        results[name] = answers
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
    active_systems = systems
    raw_books = payload.get("books")
    if isinstance(raw_books, list) and len(raw_books) == 2 and all(
        isinstance(b, str) for b in raw_books
    ):
        book_pair = (raw_books[0], raw_books[1])
        print(f"Using balanced dual-book retrieval for books {book_pair}.", flush=True)
        active_systems = _with_dual_book_retrieval(systems, book_pair)

    raw_titles = payload.get("book_titles")
    book_titles: tuple[str, ...] = (
        tuple(t for t in raw_titles if isinstance(t, str) and t.strip())
        if isinstance(raw_titles, list)
        else ()
    )

    results: dict[str, dict[str, object]] = {}
    for name, system in active_systems.items():
        start = time.perf_counter()
        print(
            f"Generating chapter for system '{name}' ({len(payload['outline'])} paragraphs)...",
            flush=True,
        )
        if isinstance(system, (ZeroShotLLMSystem, RAGSystem)) and book_titles:
            chapter = system.write_chapter(
                payload["title"], payload["outline"], book_titles=book_titles
            )
        else:
            chapter = system.write_chapter(payload["title"], payload["outline"])
        results[name] = asdict(chapter)
        print(f"Finished chapter '{name}' in {time.perf_counter() - start:.1f}s.", flush=True)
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


# Live Task 1 default (hard-negative dev sweep gives 0.5583, F1 = 0.8727; identical Task 1 scores).
DEFAULT_ABSTENTION_THRESHOLD = 0.5418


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
    return HybridRetriever(
        sparse=BM25Index.load(index_dir),
        dense=DenseIndex.load(index_dir),
        embedder=active_embedder,
        reranker=active_reranker,
        abstention_threshold=DEFAULT_ABSTENTION_THRESHOLD,
    )


def _without_abstention_gate(retriever: Retriever) -> Retriever:
    """Return a non-abstaining view of HybridRetriever for creative Task 2 blending.

    Task 2 cross-genre outlines combine two unrelated books, so Task 1's strict QA
    threshold rejects single-genre passages; reusing the loaded indexes and models
    with abstention_threshold=None avoids extra memory while preserving both books.
    """
    if isinstance(retriever, HybridRetriever):
        return retriever.with_abstention_threshold(None)
    return retriever


def _with_dual_book_retrieval(
    systems: dict[str, BenchmarkSystem],
    book_ids: tuple[str, str],
) -> dict[str, BenchmarkSystem]:
    """Wrap retrieval-backed systems with DualBookRetriever for balanced Task 2 chapters.

    Rebuilds IRSystem and RAGSystem instances around an unthresholded DualBookRetriever
    so Task 1 QA keeps its strict abstention gate while Task 2 pulls ~50/50 from both
    books even across unrelated genres.
    """
    wrapped: dict[str, BenchmarkSystem] = {}
    for name, system in systems.items():
        if isinstance(system, IRSystem):
            wrapped[name] = IRSystem(
                DualBookRetriever(
                    _without_abstention_gate(system._retriever),
                    book_ids,
                    abstention_threshold=None,
                ),
                top_k=system._top_k,
            )
        elif isinstance(system, RAGSystem):
            wrapped[name] = RAGSystem(
                DualBookRetriever(
                    _without_abstention_gate(system._retriever),
                    book_ids,
                    abstention_threshold=None,
                ),
                system._llm,
                top_k_qa=system._top_k_qa,
                top_k_chapter=max(system._top_k_chapter, 4),
                max_new_tokens_qa=system._max_new_tokens_qa,
                max_new_tokens_chapter=system._max_new_tokens_chapter,
                temperature_qa=system._temperature_qa,
                temperature_chapter=system._temperature_chapter,
            )
        else:
            wrapped[name] = system
    return wrapped


def _load_json(path: Path) -> object:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
