"""Deterministic lexical reranker (no model download).

score = (1 - weight) * retrieval_prior + weight * query_coverage

- query_coverage: share of the query's content words (stopwords removed) found in
  the chunk. Unlike Jaccard it does not divide by the chunk's length, so a long
  chunk that answers the question is not beaten by a short one sharing one word.
- retrieval_prior: the incoming retrieval score min-max normalised over the
  candidates, so the order the retrievers agreed on is adjusted, not discarded.

ADR-0004 has the benchmark that motivated this (the earlier pure-Jaccard version
lowered recall@5 from 0.931 to 0.806)."""
from __future__ import annotations

from app.rag.text import content_tokens
from app.rag.types import RetrievedChunk


class LexicalReranker:
    def __init__(self, weight: float = 0.3):
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight must be in [0, 1]")
        self.weight = weight

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        if not candidates:
            return []
        q = set(content_tokens(query))
        scores = [c.score for c in candidates]
        lo, hi = min(scores), max(scores)
        span = hi - lo
        rescored = []
        for c in candidates:
            coverage = len(q & set(content_tokens(c.text))) / len(q) if q else 0.0
            prior = (c.score - lo) / span if span else 1.0
            score = (1 - self.weight) * prior + self.weight * coverage
            rescored.append(RetrievedChunk(id=c.id, text=c.text, score=score,
                                           metadata={**c.metadata, "retrieval_score": c.score,
                                                     "query_coverage": round(coverage, 4)}))
        # sort is stable: ties keep the incoming retrieval order
        rescored.sort(key=lambda x: x.score, reverse=True)
        return rescored[:top_n]
