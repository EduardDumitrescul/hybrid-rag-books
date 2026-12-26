"""Unit tests for HuggingFaceLLMClient validation and helpers (no torch/GPU required)."""

from __future__ import annotations

import pytest

from hybrid_rag_books.generation import ChatMessage, GenerationRequest, HuggingFaceLLMClient
from hybrid_rag_books.generation.hf_llm import _build_generation_kwargs, _strip_thinking_block


@pytest.mark.parametrize(
    ("kwargs", "expected_error"),
    [
        ({"model_id": "   "}, "model_id must be non-empty"),
        ({"tokenizer": object()}, "Pass both tokenizer and model together"),
        ({"model": object()}, "Pass both tokenizer and model together"),
    ],
)
def test_hf_llm_rejects_invalid_init_params(
    kwargs: dict[str, object],
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        HuggingFaceLLMClient(**kwargs)  # type: ignore[arg-type]


def test_build_generation_kwargs_uses_greedy_for_zero_temperature() -> None:
    req = GenerationRequest(
        messages=(ChatMessage(role="user", content="Hi"),),
        max_new_tokens=64,
        temperature=0.0,
    )

    assert _build_generation_kwargs(req) == {
        "max_new_tokens": 64,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "top_k": None,
    }


def test_build_generation_kwargs_enables_sampling_for_positive_temperature() -> None:
    req = GenerationRequest(
        messages=(ChatMessage(role="user", content="Hi"),),
        max_new_tokens=128,
        temperature=0.7,
    )

    assert _build_generation_kwargs(req) == {
        "max_new_tokens": 128,
        "do_sample": True,
        "temperature": 0.7,
    }


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>\nstep 1\n</think>\n\nBaker Street.", "Baker Street."),
        ("<think>\ntruncated reasoning...", ""),
        ("Direct answer without thinking tags.", "Direct answer without thinking tags."),
    ],
)
def test_strip_thinking_block_removes_reasoning_only(raw: str, expected: str) -> None:
    assert _strip_thinking_block(raw) == expected


def test_render_prompt_forwards_generation_and_thinking_flags() -> None:
    captured: dict[str, object] = {}

    class _FakeChatTokenizer:
        def apply_chat_template(self, messages: object, **kwargs: object) -> str:
            captured["messages"] = messages
            captured.update(kwargs)
            return "<prompt>"

    client = HuggingFaceLLMClient(
        enable_thinking=True,
        tokenizer=_FakeChatTokenizer(),
        model=object(),
    )
    req = GenerationRequest(
        messages=(ChatMessage(role="user", content="Hello"),),
        max_new_tokens=32,
        temperature=0.0,
    )

    assert client._render_prompt(req) == "<prompt>"
    assert captured == {
        "messages": [{"role": "user", "content": "Hello"}],
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": True,
    }
