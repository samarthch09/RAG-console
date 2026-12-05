"""Dense retriever backed by Qdrant + OpenAI embeddings.

Integration-only: external libraries are imported lazily inside methods so this
module stays importable (and the test suite stays offline). Exercise it with the
optional real-provider integration suite, not unit CI."""
from __future__ import annotations

from app.core.config import get_settings
from app.rag.types import RetrievedChunk


class QdrantDenseRetriever:
    def __init__(self, collection: str = "docs"):
        self._collection = collection
        self._settings = get_settings()

    def search(self, query: str, top_k: int = 10, filters: dict | None = None) -> list[RetrievedChunk]:
        from qdrant_client import QdrantClient  # lazy
        from data_loader import embed_texts       # reuse existing embedding path

        client = QdrantClient(url=self._settings.qdrant_url, api_key=self._settings.qdrant_api_key, timeout=30)
        query_vec = embed_texts([query])[0]
        qfilter = self._build_filter(filters)
        hits = client.search(collection_name=self._collection, query_vector=query_vec,
                             with_payload=True, limit=top_k, query_filter=qfilter)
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
