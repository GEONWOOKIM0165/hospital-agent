"""OpenAI embeddings for standalone use (the application injects its own cached embedder)."""

from __future__ import annotations

import os
from collections.abc import Sequence

from .llm import LLMNotConfigured

DEFAULT_EMBED_MODEL = "text-embedding-3-small"


class OpenAIEmbeddingClient:
    """Batched ``embeddings.create`` with the SDK's built-in retry/backoff.

    v1 sent the whole corpus in one request (the API caps inputs per request) and defaulted to a
    3072-d model; this client batches and defaults to ``EMBED_MODEL`` or ``text-embedding-3-small``.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 128,
        timeout_s: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
        if not key:
            raise LLMNotConfigured("OPENAI_API_KEY is not set")
        from openai import OpenAI

        self.model = model or os.getenv("EMBED_MODEL") or DEFAULT_EMBED_MODEL
        self._batch_size = max(1, batch_size)
        self._client = OpenAI(
            api_key=key,
            base_url=base_url or os.getenv("OPENAI_BASE_URL") or None,
            timeout=timeout_s,
            max_retries=max_retries,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        items = list(texts)
        for start in range(0, len(items), self._batch_size):
            batch = items[start : start + self._batch_size]
            response = self._client.embeddings.create(model=self.model, input=batch)
            out.extend(list(d.embedding) for d in sorted(response.data, key=lambda d: d.index))
        return out


def default_embedder_from_env() -> OpenAIEmbeddingClient | None:
    try:
        return OpenAIEmbeddingClient()
    except LLMNotConfigured:
        return None
