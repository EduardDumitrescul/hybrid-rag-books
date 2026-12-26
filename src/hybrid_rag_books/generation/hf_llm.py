"""Hugging Face chat-generation adapter for Qwen3 models (lazy torch/transformers)."""

from __future__ import annotations

import re
from typing import Any

from hybrid_rag_books.generation.base import GenerationRequest

DEFAULT_LLM_MODEL = "Qwen/Qwen3-4B"
_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>\s*|$)", re.DOTALL)


class HuggingFaceLLMClient:
    """Implements LLMClient using Qwen3 chat models with optional thinking mode."""

    def __init__(
        self,
        model_id: str = DEFAULT_LLM_MODEL,
        *,
        enable_thinking: bool = False,
        device: str | None = None,
        tokenizer: Any = None,
        model: Any = None,
    ) -> None:
        if not model_id.strip():
            raise ValueError("model_id must be non-empty.")
        if (tokenizer is None) != (model is None):
            raise ValueError("Pass both tokenizer and model together, or neither.")

        self.model_id = model_id
        self._enable_thinking = enable_thinking
        self._device = device
        self._tokenizer = tokenizer
        self._model = model

    def generate(self, request: GenerationRequest) -> str:
        """Render chat messages, run generation, and return only the assistant reply text."""
        self._ensure_loaded()
        import torch

        prompt_text = self._render_prompt(request)
        encoded = self._tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        if self._device is not None:
            encoded = {k: v.to(self._device) for k, v in encoded.items()}
        prompt_len = encoded["input_ids"].shape[1]

        gen_kwargs = _build_generation_kwargs(request)
        with torch.no_grad():
            output_ids = self._model.generate(**encoded, **gen_kwargs)

        new_tokens = output_ids[0, prompt_len:]
        raw_text = str(self._tokenizer.decode(new_tokens, skip_special_tokens=True))
        return _strip_thinking_block(raw_text).strip()

    def _render_prompt(self, request: GenerationRequest) -> str:
        messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]
        return str(
            self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self._enable_thinking,
            )
        )

    def _ensure_loaded(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        dtype = torch.float16 if self._device.startswith("cuda") else torch.float32
        print(f"Loading {self.model_id} on {self._device} ({dtype})...", flush=True)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype).to(
            self._device
        )
        self._model.eval()


def _build_generation_kwargs(request: GenerationRequest) -> dict[str, Any]:
    """Map GenerationRequest decoding settings to transformers generate() kwargs."""
    if request.temperature == 0.0:
        return {
            "max_new_tokens": request.max_new_tokens,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
        }
    return {
        "max_new_tokens": request.max_new_tokens,
        "do_sample": True,
        "temperature": request.temperature,
    }


def _strip_thinking_block(text: str) -> str:
    """Remove any <think>...</think> reasoning block so callers receive the final answer."""
    return _THINK_BLOCK_RE.sub("", text)
