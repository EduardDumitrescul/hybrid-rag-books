"""Deterministic unit tests for ZeroShotLLMSystem."""

from __future__ import annotations

from hybrid_rag_books.generation.base import GenerationRequest
from hybrid_rag_books.systems import ZeroShotLLMSystem


class _RecordingFakeLLM:
    model_id = "fake/llm"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> str:
        self.requests.append(request)
        return self._responses.pop(0)


def test_answer_question_uses_zero_shot_prompt_without_citations() -> None:
    llm = _RecordingFakeLLM(["  Victor Frankenstein.  "])
    result = ZeroShotLLMSystem(llm).answer_question("Who built the creature?")

    assert result.system == "llm"
    assert result.answer == "Victor Frankenstein."
    assert result.citations == ()
    assert result.abstained is False
    assert llm.requests[0].temperature == 0.0


def test_write_chapter_chains_previous_paragraph_for_continuity() -> None:
    llm = _RecordingFakeLLM(["Paragraph one.", "Paragraph two."])
    chapter = ZeroShotLLMSystem(llm).write_chapter("Meeting", ["First beat.", "Second beat."])

    assert chapter.paragraphs == ("Paragraph one.", "Paragraph two.")
    assert chapter.citations_per_paragraph == ((), ())
    assert (
        "Previous paragraph (continue from here, do NOT repeat it):\nParagraph one."
        in llm.requests[1].messages[1].content
    )
