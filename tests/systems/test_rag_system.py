"""Deterministic unit tests for RAGSystem."""

from __future__ import annotations

import pytest

from hybrid_rag_books.chunking.base import Chunk
from hybrid_rag_books.generation.base import GenerationRequest
from hybrid_rag_books.generation.prompts import ABSTENTION_TEXT
from hybrid_rag_books.indexing.base import SearchHit
from hybrid_rag_books.retrieval.base import RetrievalResult
from hybrid_rag_books.systems import RAGSystem


class _FakeRetriever:
    def __init__(self, results: dict[str, RetrievalResult]) -> None:
        self._results = results
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, top_k: int = 3) -> RetrievalResult:
        self.calls.append((query, top_k))
        return self._results[query]


class _RecordingFakeLLM:
    model_id = "fake/llm"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> str:
        self.requests.append(request)
        return self._responses.pop(0)


def _make_hit(chunk_id: str, text: str) -> SearchHit:
    return SearchHit(
        chunk=Chunk(chunk_id, "84", "CHAPTER I", text, 0, len(text)),
        score=0.9,
        rank=1,
    )


def test_answer_question_abstains_without_calling_llm_when_retrieval_abstains() -> None:
    llm = _RecordingFakeLLM([])
    retriever = _FakeRetriever({"q": RetrievalResult((), True, 0.1)})

    result = RAGSystem(retriever, llm, top_k_qa=4).answer_question("q")

    assert result.system == "rag"
    assert result.abstained is True
    assert result.answer == ABSTENTION_TEXT
    assert result.citations == ()
    assert result.top_score == pytest.approx(0.1)
    assert llm.requests == []
    assert retriever.calls == [("q", 4)]


def test_answer_question_generates_cited_answer_from_retrieved_hits() -> None:
    hit = _make_hit("84:0:1", "Ingolstadt is where Victor created it.")
    llm = _RecordingFakeLLM(["Ingolstadt [84 | CHAPTER I | 84:0:1]."])
    retriever = _FakeRetriever({"Where?": RetrievalResult((hit,), False, 0.85)})

    result = RAGSystem(retriever, llm).answer_question("Where?")

    assert result.abstained is False
    assert result.answer == "Ingolstadt [84 | CHAPTER I | 84:0:1]."
    assert result.citations == (hit,)
    assert result.top_score == pytest.approx(0.85)
    assert "[84 | CHAPTER I | 84:0:1]" in llm.requests[0].messages[1].content


def test_answer_question_clears_citations_when_llm_refuses() -> None:
    hit = _make_hit("84:0:1", "Irrelevant text.")
    llm = _RecordingFakeLLM([ABSTENTION_TEXT])
    retriever = _FakeRetriever({"q": RetrievalResult((hit,), False, 0.5)})

    result = RAGSystem(retriever, llm).answer_question("q")

    assert result.abstained is True
    assert result.answer == ABSTENTION_TEXT
    assert result.citations == ()
    assert result.top_score == pytest.approx(0.5)


def test_write_chapter_grounds_and_chains_paragraphs() -> None:
    hit = _make_hit("1661:0:0", "Fog rolled down Baker Street.")
    llm = _RecordingFakeLLM(["First para.", "Second para."])
    retriever = _FakeRetriever(
        {
            "beat 1": RetrievalResult((hit,), False, 0.8),
            "beat 2": RetrievalResult((), True, 0.1),
        }
    )

    chapter = RAGSystem(retriever, llm, top_k_chapter=2).write_chapter("Fog", ["beat 1", "beat 2"])

    assert chapter.paragraphs == ("First para.", "Second para.")
    assert chapter.citations_per_paragraph == ((hit,), ())
    assert retriever.calls == [("beat 1", 2), ("beat 2", 2)]
    assert (
        "Previous paragraph (continue from here, do NOT repeat it):\nFirst para."
        in llm.requests[1].messages[1].content
    )
    assert "Reference passages:" not in llm.requests[1].messages[1].content


@pytest.mark.parametrize(
    ("kwargs", "expected_error"),
    [
        ({"top_k_qa": 0}, "top_k_qa and top_k_chapter must be positive"),
        ({"top_k_chapter": -1}, "top_k_qa and top_k_chapter must be positive"),
        ({"max_new_tokens_qa": 0}, "max_new_tokens must be positive"),
        ({"temperature_chapter": float("nan")}, "temperature must be finite and non-negative"),
    ],
)
def test_rag_system_rejects_invalid_init_params(
    kwargs: dict[str, object],
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        RAGSystem(_FakeRetriever({}), _RecordingFakeLLM([]), **kwargs)  # type: ignore[arg-type]


def test_rag_system_rejects_blank_inputs() -> None:
    retriever = _FakeRetriever({})
    system = RAGSystem(retriever, _RecordingFakeLLM([]))

    with pytest.raises(ValueError, match="question must be non-empty"):
        system.answer_question("  ")
    with pytest.raises(ValueError, match="title must be non-empty"):
        system.write_chapter(" ", ["beat"])
    with pytest.raises(ValueError, match="outline line must be non-empty"):
        system.write_chapter("Title", ["  "])
    assert retriever.calls == []
