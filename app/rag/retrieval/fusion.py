"""Reciprocal Rank Fusion for combining heterogeneous ranked lists."""
from __future__ import annotations

from app.rag.types import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]], k: int = 60, top_k: int | None = None
) -> list[RetrievedChunk]:
    scores: dict[str, float] = {}
    best: dict[str, RetrievedChunk] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked):
            scores[item.id] = scores.get(item.id, 0.0) + 1.0 / (k + rank + 1)
            if item.id not in best:
                best[item.id] = item
    fused = [
        RetrievedChunk(id=cid, text=best[cid].text, score=score, metadata=dict(best[cid].metadata))
        for cid, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ]
    return fused[:top_k] if top_k else fused
