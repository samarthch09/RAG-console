"""Deterministic lexical-overlap reranker (no model download). A cross-encoder
reranker can be swapped in behind the same interface."""
from __future__ import annotations

from app.rag.retrieval.bm25 import tokenize
from app.rag.types import RetrievedChunk


class LexicalReranker:
    def rerank(self, query: str, candidates: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        q = set(tokenize(query))
        rescored = []
        for c in candidates:
            toks = set(tokenize(c.text))
            overlap = len(q & toks) / (len(q | toks) or 1)  # Jaccard
            rescored.append(RetrievedChunk(id=c.id, text=c.text, score=overlap, metadata=dict(c.metadata)))
        rescored.sort(key=lambda x: x.score, reverse=True)
        return rescored[:top_n]
