"""Embedder seam (structurally ``main.llm.port.Embedder``) and a deterministic offline embedder."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Protocol

from .utils import char_ngrams


class EmbedderLike(Protocol):
    model: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Signed feature hashing of character n-grams, L2-normalised.

    Deterministic across processes (``blake2b``, not Python's salted ``hash``), needs no network,
    and behaves like a lexical similarity: good enough for offline tests and demos of the dense
    channel, not a substitute for a real embedding model.
    """

    def __init__(self, dim: int = 256, ngram: int = 2) -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self.dim = dim
        self.ngram = ngram
        self.model = f"hashing-char{ngram}-{dim}"

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for gram in char_ngrams(text, self.ngram):
            h = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]
