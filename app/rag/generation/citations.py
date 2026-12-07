"""Validate that every citation refers to a chunk that was actually retrieved,
dropping any that the model hallucinated."""
from __future__ import annotations

from app.rag.types import RetrievedChunk


def validate_citations(citations: list[dict], context: list[RetrievedChunk]) -> tuple[list[dict], list[dict]]:
    by_id = {c.id: c for c in context}
    kept, dropped = [], []
    for cit in citations:
        cid = str(cit.get("chunk_id", ""))
        src = by_id.get(cid)
        if src is None:
            dropped.append(cit)
            continue
        snippet = cit.get("snippet")
        if snippet and snippet.strip() and snippet.strip()[:80] not in src.text:
            # snippet not grounded in the cited chunk -> drop
            dropped.append(cit)
            continue
        enriched = dict(cit)
        enriched.setdefault("document_id", src.metadata.get("document_id"))
        enriched.setdefault("filename", src.metadata.get("filename"))
        enriched.setdefault("page_number", src.metadata.get("page_number"))
        enriched.setdefault("score", src.score)
        kept.append(enriched)
    return kept, dropped
