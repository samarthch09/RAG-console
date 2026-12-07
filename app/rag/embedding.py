"""Embedders turn text into vectors for the dense index.

`HashingEmbedder` needs no network or model download: it hashes word unigrams
and bigrams into a fixed-size vector. It is a weak semantic model, but it is
deterministic, so tests and offline demos run anywhere. Production uses
`OpenAIEmbedder` (app/integrations/openai/embedder.py)."""
from __future__ import annotations

import hashlib
import math
from typing import Protocol, Sequence

from app.rag.text import content_tokens


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class HashingEmbedder:
    def __init__(self, dim: int = 384):
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            toks = content_tokens(text)
            for feature in toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]:
                i, sign = self._bucket(feature)
                vec[i] += sign
            norm = math.sqrt(sum(v * v for v in vec))
            out.append([v / norm for v in vec] if norm else vec)
        return out
