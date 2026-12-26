"""Hugging Face dense embedder adapter (lazy-imports torch/transformers for Colab T4)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 32


class HuggingFaceEmbedder:
    """Implements Embedder using last-token-pooled Hugging Face encoders."""

    def __init__(
        self,
        model_id: str = DEFAULT_EMBEDDING_MODEL,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: str | None = None,
        tokenizer: Any = None,
        model: Any = None,
    ) -> None:
        if not model_id.strip():
            raise ValueError("model_id must be non-empty.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if (tokenizer is None) != (model is None):
            raise ValueError("Pass both tokenizer and model together, or neither.")

        self.model_id = model_id
        self._batch_size = batch_size
        self._max_length = max_length
        self._device = device
        self._tokenizer = tokenizer
        self._model = model

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts in batches and return L2-normalized float32 vectors."""
        if not texts:
            raise ValueError("texts must be non-empty.")
        self._ensure_loaded()

        import torch

        batches: list[np.ndarray] = []
        total_batches = (len(texts) + self._batch_size - 1) // self._batch_size
        embed_start = time.perf_counter()
        for batch_idx, start in enumerate(range(0, len(texts), self._batch_size), start=1):
            batch = list(texts[start : start + self._batch_size])
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self._max_length,
                return_tensors="pt",
            )
            if self._device is not None:
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
            with torch.no_grad():
                hidden = self._model(**encoded).last_hidden_state
                pooled = _last_token_pool(hidden, encoded["attention_mask"])
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            batches.append(normalized.cpu().numpy().astype(np.float32))
            if total_batches >= 10 and (
                batch_idx == 1 or batch_idx % 50 == 0 or batch_idx == total_batches
            ):
                elapsed = time.perf_counter() - embed_start
                eta = (elapsed / batch_idx) * (total_batches - batch_idx)
                print(
                    f"  Embedded batch {batch_idx}/{total_batches} "
                    f"({elapsed:.1f}s elapsed, ~{eta:.0f}s left)",
                    flush=True,
                )
        return np.vstack(batches)

    def _ensure_loaded(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        dtype = torch.float16 if self._device.startswith("cuda") else torch.float32
        print(f"Loading {self.model_id} on {self._device} ({dtype})...", flush=True)
        self._model = AutoModel.from_pretrained(self.model_id, torch_dtype=dtype).to(self._device)
        self._model.eval()


def _last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    """Pool each sequence at its final non-padding token (recommended for Qwen3-Embedding)."""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[range(batch_size), sequence_lengths]
