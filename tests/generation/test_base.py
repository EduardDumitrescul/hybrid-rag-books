"""Unit tests for generation contract validation."""

from __future__ import annotations

import pytest

from hybrid_rag_books.generation.base import ChatMessage, GenerationRequest


def test_chat_message_rejects_blank_content() -> None:
    with pytest.raises(ValueError, match="content must be non-empty"):
        ChatMessage(role="user", content="   ")


@pytest.mark.parametrize(
    ("messages", "max_new_tokens", "temperature", "expected_error"),
    [
        ((), 10, 0.0, "messages must be non-empty"),
        ((ChatMessage("user", "hi"),), 0, 0.0, "max_new_tokens must be positive"),
        ((ChatMessage("user", "hi"),), -1, 0.0, "max_new_tokens must be positive"),
        ((ChatMessage("user", "hi"),), 10, -0.1, "temperature must be finite and non-negative"),
        (
            (ChatMessage("user", "hi"),),
            10,
            float("nan"),
            "temperature must be finite and non-negative",
        ),
        (
            (ChatMessage("user", "hi"),),
            10,
            float("inf"),
            "temperature must be finite and non-negative",
        ),
        (
            (ChatMessage("user", "hi"),),
            10,
            float("-inf"),
            "temperature must be finite and non-negative",
        ),
    ],
)
def test_generation_request_rejects_invalid_values(
    messages: tuple[ChatMessage, ...],
    max_new_tokens: int,
    temperature: float,
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        GenerationRequest(
            messages=messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
