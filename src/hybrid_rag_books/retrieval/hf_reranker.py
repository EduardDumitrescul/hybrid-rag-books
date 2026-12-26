"""Hugging Face cross-encoder reranker adapter for Qwen3-Reranker (lazy torch/transformers)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from hybrid_rag_books.indexing.base import SearchHit

DEFAULT_RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
DEFAULT_RERANK_INSTRUCTION = (
    "Given a query about books, retrieve relevant passages that answer the query."
)
DEFAULT_MAX_LENGTH = 1024
DEFAULT_BATCH_SIZE = 8

_PROMPT_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
_PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class HuggingFaceReranker:
    """Implements Reranker using Qwen3-Reranker yes/no logit scoring in [0, 1]."""

    def __init__(
        self,
        model_id: str = DEFAULT_RERANKER_MODEL,
        *,
        instruction: str = DEFAULT_RERANK_INSTRUCTION,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: str | None = None,
        tokenizer: Any = None,
        model: Any = None,
    ) -> None:
        if not model_id.strip():
            raise ValueError("model_id must be non-empty.")
        if not instruction.strip():
            raise ValueError("instruction must be non-empty.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if (tokenizer is None) != (model is None):
            raise ValueError("Pass both tokenizer and model together, or neither.")
        if tokenizer is not None and getattr(tokenizer, "padding_side", None) != "left":
            raise ValueError("Injected tokenizer must use padding_side='left'.")

        self.model_id = model_id
        self._instruction = instruction
        self._batch_size = batch_size
        self._max_length = max_length
        self._device = device
        self._tokenizer = tokenizer
        self._model = model
        self._yes_id: int | None = None
        self._no_id: int | None = None
        self._prefix_ids: list[int] | None = None
        self._suffix_ids: list[int] | None = None

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        """Score candidate hits against query and return top_k sorted descending by [0, 1] score."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not hits:
            return []
        self._ensure_loaded()

        import torch

        bodies = [_format_body(self._instruction, query, h.chunk.text) for h in hits]
        scores: list[float] = []
        for start in range(0, len(bodies), self._batch_size):
            batch = bodies[start : start + self._batch_size]
            encoded = self._encode_batch(batch)
            if self._device is not None:
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
            with torch.no_grad():
                # Only compute lm_head logits for the final token; avoids a ~2.4 GB T4 VRAM spike.
                last_logits = self._model(**encoded, logits_to_keep=1).logits[:, -1, :]
                pair_logits = torch.stack(
                    [last_logits[:, self._no_id], last_logits[:, self._yes_id]], dim=1
                )
                probs = torch.nn.functional.log_softmax(pair_logits.float(), dim=1)[:, 1].exp()
            scores.extend(float(p) for p in probs.cpu().tolist())

        return _rank_hits(hits, scores, top_k)

    def _encode_batch(self, bodies: list[str]) -> dict[str, Any]:
        """Tokenize bodies while reserving space so prompt prefix and suffix are never clipped."""
        assert self._prefix_ids is not None and self._suffix_ids is not None
        body_budget = self._max_length - len(self._prefix_ids) - len(self._suffix_ids)
        if body_budget <= 0:
            raise ValueError(
                f"max_length={self._max_length} is too small for prompt template "
                f"({len(self._prefix_ids) + len(self._suffix_ids)} tokens)."
            )
        tokenized = self._tokenizer(
            bodies,
            padding=False,
            truncation=True,
            max_length=body_budget,
            add_special_tokens=False,
        )
        input_ids = [self._prefix_ids + ids + self._suffix_ids for ids in tokenized["input_ids"]]
        return self._tokenizer.pad(
            {"input_ids": input_ids},
            padding=True,
            return_tensors="pt",
        )

    def _ensure_loaded(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            if self._yes_id is None or self._no_id is None:
                self._cache_template_and_label_ids()
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        dtype = torch.float16 if self._device.startswith("cuda") else torch.float32
        print(f"Loading {self.model_id} on {self._device} ({dtype})...", flush=True)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=dtype).to(
            self._device
        )
        self._model.eval()
        self._cache_template_and_label_ids()

    def _cache_template_and_label_ids(self) -> None:
        yes_id = self._tokenizer.convert_tokens_to_ids("yes")
        no_id = self._tokenizer.convert_tokens_to_ids("no")
        unk_id = getattr(self._tokenizer, "unk_token_id", None)
        if yes_id is None or no_id is None:
            raise ValueError(f"Tokenizer missing 'yes'/'no' tokens (got {yes_id!r}, {no_id!r}).")
        if unk_id is not None and (yes_id == unk_id or no_id == unk_id):
            raise ValueError("Tokenizer mapped 'yes' or 'no' to unk_token_id.")
        if yes_id == no_id:
            raise ValueError(f"Tokenizer mapped 'yes' and 'no' to the same ID ({yes_id}).")
        self._yes_id = int(yes_id)
        self._no_id = int(no_id)
        self._prefix_ids = list(self._tokenizer.encode(_PROMPT_PREFIX, add_special_tokens=False))
        self._suffix_ids = list(self._tokenizer.encode(_PROMPT_SUFFIX, add_special_tokens=False))


def _format_body(instruction: str, query: str, document: str) -> str:
    """Format the middle (instruction, query, document) segment of a Qwen3-Reranker prompt."""
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"


def _rank_hits(hits: Sequence[SearchHit], scores: Sequence[float], top_k: int) -> list[SearchHit]:
    """Sort hits descending by score and assign 1-based ranks up to top_k."""
    scored = sorted(zip(hits, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [
        SearchHit(chunk=hit.chunk, score=score, rank=rank)
        for rank, (hit, score) in enumerate(scored[:top_k], start=1)
    ]
