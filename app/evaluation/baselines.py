"""Offline, deterministic components so the benchmark runs without API keys.

- `hashed_ngram_embed`: character n-gram feature hashing into a fixed-size,
  L2-normalised vector. It is a cheap *lexical-fuzzy* vector baseline, NOT a
  semantic embedding model; reports label it as such.
- `openai_embed`: real embeddings (lazy import), selected with `--embedder openai`.
- `VectorRetriever`: brute-force cosine search over an in-memory corpus.
- `ExtractiveAnswerer`: picks the best-matching sentence from the top chunks and
  cites it, giving a reproducible lower bound for answer metrics.
"""
from __future__ import annotations

from typing import Callable, Sequence

from app.rag.embedding import hashed_ngram_embed, normalise as _normalise
from app.rag.generation.extractive import ExtractiveAnswerer
from app.rag.types import RetrievedChunk

EmbedFn = Callable[[Sequence[str]], list[list[float]]]

__all__ = ["EMBEDDERS", "ExtractiveAnswerer", "VectorRetriever", "hashed_ngram_embed", "openai_embed"]


def openai_embed(texts: Sequence[str]) -> list[list[float]]:  # pragma: no cover - network
    from openai import OpenAI  # lazy
    from app.core.config import get_settings

    s = get_settings()
    res = OpenAI(api_key=s.openai_api_key).embeddings.create(model=s.embed_model, input=list(texts))
    return [d.embedding for d in res.data]


EMBEDDERS: dict[str, EmbedFn] = {"hashed-ngram": hashed_ngram_embed, "openai": openai_embed}


class VectorRetriever:
    def __init__(self, chunks: list[RetrievedChunk], embed: EmbedFn, batch_size: int = 64):
        self.chunks = chunks
        self.embed = embed
        self._vecs: list[list[float]] = []
        for i in range(0, len(chunks), batch_size):
            self._vecs.extend(_normalise(v) for v in embed([c.text for c in chunks[i:i + batch_size]]))

    def search(self, query: str, top_k: int = 10, filters: dict | None = None) -> list[RetrievedChunk]:
        q = _normalise(self.embed([query])[0])
        scored = []
        for chunk, vec in zip(self.chunks, self._vecs):
            if filters and any(chunk.metadata.get(k) != v for k, v in filters.items()):
                continue
            scored.append((sum(a * b for a, b in zip(q, vec)), chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [RetrievedChunk(id=c.id, text=c.text, score=s, metadata=dict(c.metadata))
                for s, c in scored[:top_k]]
