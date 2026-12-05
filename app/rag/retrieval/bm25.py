"""Dependency-free BM25 (Okapi) sparse retriever for hybrid search."""
from __future__ import annotations

import math
from collections import Counter

from app.rag.text import tokenize
from app.rag.types import RetrievedChunk

__all__ = ["BM25", "tokenize"]


class BM25:
    def __init__(self, documents: list[RetrievedChunk], k1: float = 1.5, b: float = 0.75):
        self.docs = documents
        self.k1, self.b = k1, b
        self._corpus = [tokenize(d.text) for d in documents]
        self._lengths = [len(t) for t in self._corpus]
        self._avgdl = (sum(self._lengths) / len(self._lengths)) if self._corpus else 0.0
        self._tf = [Counter(t) for t in self._corpus]
        df: Counter = Counter()
        for toks in self._corpus:
            df.update(set(toks))
        n = len(self._corpus)
        self._idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 10, filters: dict | None = None) -> list[RetrievedChunk]:
        q_terms = tokenize(query)
        scored: list[tuple[int, float]] = []
        for i, tf in enumerate(self._tf):
            if filters and any(self.docs[i].metadata.get(k) != v for k, v in filters.items()):
                continue
            dl = self._lengths[i] or 1
            score = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                idf = self._idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1))
                score += idf * (freq * (self.k1 + 1)) / denom
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        out = []
        for i, score in scored[:top_k]:
            d = self.docs[i]
            out.append(RetrievedChunk(id=d.id, text=d.text, score=score, metadata=dict(d.metadata)))
        return out
