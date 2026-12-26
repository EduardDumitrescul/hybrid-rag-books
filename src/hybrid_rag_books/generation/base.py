"""Source-agnostic contracts for chat-based LLM generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol

MessageRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    """A single immutable chat turn sent to an LLM client."""

    role: MessageRole
    content: str

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ValueError("content must be non-empty.")


@dataclass(frozen=True)
class GenerationRequest:
    """Prompt messages and decoding parameters for one LLM call."""

    messages: tuple[ChatMessage, ...]
    max_new_tokens: int
    temperature: float

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("messages must be non-empty.")
        if self.max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {self.max_new_tokens}")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(
                f"temperature must be finite and non-negative, got {self.temperature}"
            )


class LLMClient(Protocol):
    """Contract for pluggable open-weight LLM backends."""

    model_id: str

    def generate(self, request: GenerationRequest) -> str: ...
