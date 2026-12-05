from __future__ import annotations

from typing import Protocol

from app.rag.types import RetrievedChunk


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        ...
