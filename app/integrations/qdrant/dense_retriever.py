"""Dense retriever backed by Qdrant + OpenAI embeddings.

Integration-only: external libraries are imported lazily inside methods so this
module stays importable (and the test suite stays offline). Exercise it with the
optional real-provider integration suite, not unit CI."""
from __future__ import annotations

from typing import Callable, Sequence

from app.core.config import get_settings
from app.rag.types import RetrievedChunk


class QdrantDenseRetriever:
    def __init__(self, collection: str = "docs", *, client=None,
                 embed: Callable[[Sequence[str]], list[list[float]]] | None = None):
        self._collection = collection
        self._settings = get_settings()
        self._client = client      # injectable (e.g. QdrantClient(":memory:") in tests)
        self._embed = embed

    def _get_client(self):
        if self._client is None:
            from qdrant_client import QdrantClient  # lazy
            self._client = QdrantClient(url=self._settings.qdrant_url,
                                        api_key=self._settings.qdrant_api_key, timeout=30)
        return self._client

    def _embed_query(self, query: str) -> list[float]:
        if self._embed is None:
            from data_loader import embed_texts  # reuse existing embedding path
            self._embed = embed_texts
        return self._embed([query])[0]

    def search(self, query: str, top_k: int = 10, filters: dict | None = None) -> list[RetrievedChunk]:
        # query_points replaces the removed `search` API (qdrant-client >= 1.10)
        hits = self._get_client().query_points(
            collection_name=self._collection, query=self._embed_query(query), with_payload=True,
            limit=top_k, query_filter=self._build_filter(filters)).points
        out = []
        for h in hits:
            payload = getattr(h, "payload", None) or {}
            out.append(RetrievedChunk(
                id=str(getattr(h, "id", "")), text=payload.get("text", ""),
                score=float(getattr(h, "score", 0.0)),
                metadata={"document_id": payload.get("source"),
                          "page_number": payload.get("page_number"),
                          "chunk_index": payload.get("chunk_index")},
            ))
        return out

    @staticmethod
    def _build_filter(filters: dict | None):
        if not filters:
            return None
        from qdrant_client.models import FieldCondition, Filter, MatchValue  # lazy
        must = [FieldCondition(key=k, match=MatchValue(value=v)) for k, v in filters.items()]
        return Filter(must=must)
