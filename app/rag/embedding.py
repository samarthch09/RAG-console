"""Embedders turn text into vectors for the dense index.

`HashingEmbedder` needs no network or model: it hashes character n-grams of
each word into a fixed-size vector (the "hashed-ngram" baseline in the
benchmark reports). It matches spelling, not meaning, so it is a lexical-fuzzy
baseline, not a semantic model, but it is deterministic and runs anywhere,
which is what tests and offline demos need. Production uses `OpenAIEmbedder`
(app/integrations/openai/embedder.py)."""
from __future__ import annotations

import math
import zlib
from typing import Protocol, Sequence

from app.rag.text import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


def normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def hashed_ngram_embed(texts: Sequence[str], dim: int = 2048,
                       n_range: tuple[int, int] = (3, 5)) -> list[list[float]]:
    out = []
    for text in texts:
        vec = [0.0] * dim
        for word in tokenize(text):
            padded = f"#{word}#"
            for n in range(n_range[0], n_range[1] + 1):
                for i in range(max(1, len(padded) - n + 1)):
                    h = zlib.crc32(padded[i:i + n].encode())
                    vec[h % dim] += 1.0 if (h >> 31) & 1 == 0 else -1.0
        out.append(normalise(vec))
    return out


class HashingEmbedder:
    def __init__(self, dim: int = 2048):
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim
        self.name = f"hashed-ngram-{dim}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return hashed_ngram_embed(texts, dim=self.dim)
