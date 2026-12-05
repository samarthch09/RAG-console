from __future__ import annotations

from typing import Protocol

from app.rag.retrieval.fusion import reciprocal_rank_fusion
from app.rag.types import RetrievedChunk


class Retriever(Protocol):
    def search(self, query: str, top_k: int = 10, filters: dict | None = None) -> list[RetrievedChunk]:
        ...


class HybridRetriever:
    """Fuses a dense and a sparse retriever via Reciprocal Rank Fusion."""

    def __init__(self, dense: Retriever | None, sparse: Retriever | None, rrf_k: int = 60):
        if dense is None and sparse is None:
            raise ValueError("HybridRetriever needs at least one backend")
        self.dense, self.sparse, self.rrf_k = dense, sparse, rrf_k

    def search(self, query: str, top_k: int = 10, candidate_k: int = 40,
               filters: dict | None = None, mode: str = "hybrid") -> list[RetrievedChunk]:
        lists: list[list[RetrievedChunk]] = []
        if mode in ("hybrid", "dense") and self.dense is not None:
            lists.append(self.dense.search(query, candidate_k, filters))
        if mode in ("hybrid", "sparse") and self.sparse is not None:
            lists.append(self.sparse.search(query, candidate_k, filters))
        if len(lists) == 1:
            return lists[0][:top_k]
        return reciprocal_rank_fusion(lists, k=self.rrf_k, top_k=top_k)
