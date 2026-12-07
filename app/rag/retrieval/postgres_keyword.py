"""Keyword retrieval with Postgres full-text search, the sparse half of live hybrid search.

The query's content words are OR-ed (`a | b | c`) so a chunk matching some of
them still ranks, the way BM25 behaves, rather than requiring every word.
`ts_rank_cd` orders by how many terms match and how close together they are.
The WHERE clause uses the same `to_tsvector('english', text)` expression as the
GIN index `ix_chunks_text_fts`, so Postgres can use the index.

Every search must name a workspace_id: an unscoped query is refused, not run."""
from __future__ import annotations

import uuid

from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.rag.text import content_tokens
from app.rag.types import RetrievedChunk

_ALLOWED_FILTERS = {"workspace_id", "document_id"}


class PostgresKeywordRetriever:
    def __init__(self, engine: Engine, max_terms: int = 32):
        self.engine, self.max_terms = engine, max_terms

    def search(self, query: str, top_k: int = 10, filters: dict | None = None) -> list[RetrievedChunk]:
        filters = filters or {}
        if "workspace_id" not in filters:
            raise ValueError("keyword search must be scoped to a workspace_id")
        unknown = set(filters) - _ALLOWED_FILTERS
        if unknown:
            raise ValueError(f"unsupported filters: {sorted(unknown)}")
        # content_tokens yields [a-z0-9]+ only, so the terms are safe tsquery syntax.
        terms = list(dict.fromkeys(content_tokens(query)))[: self.max_terms]
        if not terms:
            return []
        params = {"q": " | ".join(terms), "ws": uuid.UUID(str(filters["workspace_id"])), "k": top_k}
        doc_clause = ""
        if "document_id" in filters:
            doc_clause, params["doc"] = "AND c.document_id = :doc", uuid.UUID(str(filters["document_id"]))
        sql = text(f"""
            SELECT c.id, c.text, c.document_id, c.chunk_index, c.page_number, c.section_title,
                   d.filename, ts_rank_cd(to_tsvector('english', c.text), q) AS score
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            CROSS JOIN to_tsquery('english', :q) AS q
            WHERE c.workspace_id = :ws {doc_clause}
              AND to_tsvector('english', c.text) @@ q
            ORDER BY score DESC, c.id
            LIMIT :k""")
        with self.engine.connect() as conn:
            rows = conn.execute(sql, params).mappings().all()
        return [RetrievedChunk(id=str(r["id"]), text=r["text"], score=float(r["score"]), metadata={
            "workspace_id": str(filters["workspace_id"]), "document_id": str(r["document_id"]),
            "chunk_index": r["chunk_index"], "page_number": r["page_number"],
            "section_title": r["section_title"], "filename": r["filename"]}) for r in rows]
