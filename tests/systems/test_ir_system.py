"""Deterministic unit tests for IRSystem."""

from __future__ import annotations

import pytest

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.indexing.base import SearchHit
from hybrid_rag_books.retrieval.base import RetrievalResult
from hybrid_rag_books.systems import NOT_FOUND_TEXT, IRSystem


class _FakeRetriever:
    def __init__(self, results: dict[str, RetrievalResult]) -> None:
        self._results = results
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult:
        self.calls.append((query, top_k))
        return self._results[query]


def _make_hit(chunk_id: str, text: str) -> SearchHit:
    return SearchHit(
        chunk=Chunk(chunk_id, "84", "CHAPTER I", text, 0, len(text)),
        score=0.9,
        rank=1,
    )


def test_answer_question_returns_verbatim_passages_and_citations() -> None:
    hits = (_make_hit("c1", "  First passage.  "), _make_hit("c2", "Second passage."))
    retriever = _FakeRetriever({"q": RetrievalResult(hits, False, 0.9)})
    system = IRSystem(retriever, top_k=2)

    result = system.answer_question("q")

    assert result.system == "ir"
    assert result.abstained is False
    assert result.answer == "First passage.\n\nSecond passage."
    assert result.citations == hits
    assert result.top_score == pytest.approx(0.9)
    assert retriever.calls == [("q", 2)]


def test_answer_question_returns_not_found_when_abstained() -> None:
    system = IRSystem(_FakeRetriever({"q": RetrievalResult((), True, 0.1)}))

    result = system.answer_question("q")

    assert result.abstained is True
    assert result.answer == NOT_FOUND_TEXT
    assert result.citations == ()
    assert result.top_score == pytest.approx(0.1)


def test_write_chapter_retrieves_one_passage_per_outline_line() -> None:
    hit = _make_hit("c1", "Rain fell on Baker Street.")
    retriever = _FakeRetriever(
        {
            "line 1": RetrievalResult((hit,), False, 0.8),
            "line 2": RetrievalResult((), True, 0.1),
        }
    )
    chapter = IRSystem(retriever).write_chapter("Title", ["line 1", "line 2"])

    assert chapter.paragraphs == ("Rain fell on Baker Street.", NOT_FOUND_TEXT)
    assert chapter.citations_per_paragraph == ((hit,), ())
    assert retriever.calls == [("line 1", 4), ("line 2", 4)]


def test_write_chapter_deduplicates_and_balances_books_across_paragraphs() -> None:
    def _book_hit(book_id: str, idx: int, score: float) -> SearchHit:
        chunk = Chunk(
            chunk_id=f"{book_id}:1:{idx}",
            book_id=book_id,
            chapter="Ch 1",
            text=f"{book_id} passage {idx}",
            start_char=0,
            end_char=10,
        )
        return SearchHit(chunk=chunk, score=score, rank=idx + 1)

    h120_a = _book_hit("120", 0, 0.95)
    h40010_a = _book_hit("40010", 0, 0.90)
    h120_b = _book_hit("120", 1, 0.88)
    retriever = _FakeRetriever(
        {
            "line 1": RetrievalResult((h120_a, h40010_a), False, 0.95),
            "line 2": RetrievalResult((h120_a, h40010_a), False, 0.95),
            "line 3": RetrievalResult((h120_b, h40010_a), False, 0.88),
        }
    )

    chapter = IRSystem(retriever).write_chapter("Sea", ["line 1", "line 2", "line 3"])

    chosen_ids = [c[0].chunk.chunk_id for c in chapter.citations_per_paragraph]
    assert chosen_ids == ["120:1:0", "40010:1:0", "120:1:1"]


@pytest.mark.parametrize("top_k", [0, -1])
def test_ir_system_rejects_non_positive_top_k(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k must be positive"):
        IRSystem(_FakeRetriever({}), top_k=top_k)


def test_ir_system_rejects_blank_inputs() -> None:
    system = IRSystem(_FakeRetriever({}))

    with pytest.raises(ValueError, match="question must be non-empty"):
        system.answer_question("   ")
    with pytest.raises(ValueError, match="title must be non-empty"):
        system.write_chapter("  ", ["line"])
    with pytest.raises(ValueError, match="outline line must be non-empty"):
        system.write_chapter("Title", ["   "])
