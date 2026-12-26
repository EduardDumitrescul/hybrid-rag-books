"""LLM generation contracts and prompt builders."""

from hybrid_rag_books.generation.base import ChatMessage, GenerationRequest, LLMClient
from hybrid_rag_books.generation.hf_llm import DEFAULT_LLM_MODEL, HuggingFaceLLMClient
from hybrid_rag_books.generation.prompts import (
    ABSTENTION_TEXT,
    build_chapter_paragraph_messages,
    build_rag_qa_messages,
    build_zero_shot_qa_messages,
)

__all__ = [
    "ABSTENTION_TEXT",
    "DEFAULT_LLM_MODEL",
    "ChatMessage",
    "GenerationRequest",
    "HuggingFaceLLMClient",
    "LLMClient",
    "build_chapter_paragraph_messages",
    "build_rag_qa_messages",
    "build_zero_shot_qa_messages",
]
