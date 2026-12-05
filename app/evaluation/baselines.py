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

import math
import zlib
from typing import Callable, Sequence

from app.rag.text import SENTENCE_RE as _SENTENCE_RE
from app.rag.text import content_tokens as _content_tokens, tokenize as _tokens
from app.rag.types import RetrievedChunk

EmbedFn = Callable[[Sequence[str]], list[list[float]]]


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def hashed_ngram_embed(texts: Sequence[str], dim: int = 2048, n_range: tuple[int, int] = (3, 5)) -> list[list[float]]:
    out = []
    for text in texts:
        vec = [0.0] * dim
        for word in _tokens(text):
            padded = f"#{word}#"
            for n in range(n_range[0], n_range[1] + 1):
                for i in range(max(1, len(padded) - n + 1)):
                    h = zlib.crc32(padded[i:i + n].encode())
                    vec[h % dim] += 1.0 if (h >> 31) & 1 == 0 else -1.0
        out.append(_normalise(vec))
    return out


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


class ExtractiveAnswerer:
    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> dict:
        q = set(_content_tokens(question))
        picked: list[tuple[str, str]] = []
        for ctx in contexts[: self.max_sentences]:
            best, best_score = None, 0.0
            for sent in _SENTENCE_RE.split(ctx.text):
                toks = set(_content_tokens(sent))
                score = len(q & toks) / (len(toks) or 1)
                if score > best_score:
                    best, best_score = sent.strip(), score
            if best:
                picked.append((ctx.id, best))
        return {
            "answer": " ".join(s for _, s in picked),
            "citations": [{"chunk_id": cid, "snippet": s[:80]} for cid, s in picked],
            "usage": {"model": "extractive-baseline"},
        }
