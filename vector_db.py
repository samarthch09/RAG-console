import os
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct


class QdrantStorage:
    def __init__(self, url: str | None = None, collection: str = "docs", dim: int = 3072,
                 client: QdrantClient | None = None):
        if client is None:
            url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
            api_key = os.getenv("QDRANT_API_KEY") or None
            client = QdrantClient(url=url, api_key=api_key, timeout=30)
        self.client = client
        self.collection = collection
        self.dim = dim
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def stats(self) -> dict:
        """Return collection-level stats used to power the dashboard."""
        info = self.client.get_collection(self.collection)
        return {
            "points_count": info.points_count or 0,
            # `vectors_count` was removed from CollectionInfo in newer qdrant-client releases
            "vectors_count": getattr(info, "indexed_vectors_count", None) or 0,
            "status": str(info.status),
            "dim": self.dim,
        }

    def list_sources(self) -> list[str]:
        """Best-effort distinct list of ingested source documents."""
        sources = set()
        next_offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection,
                with_payload=True,
                with_vectors=False,
                limit=256,
                offset=next_offset,
            )
            for p in points:
                src = (p.payload or {}).get("source")
                if src:
                    sources.add(src)
            if next_offset is None:
                break
        return sorted(sources)

    def health(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    def upsert(self, ids, vectors, payloads):
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(self.collection, points=points)

    def search(self, query_vector, top_k: int = 5):
        # query_points replaces the removed `search` API (qdrant-client >= 1.10)
        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            with_payload=True,
            limit=top_k,
        ).points
        contexts = []
        sources = set()

        for r in results:
            payload = getattr(r, "payload", None) or {}
            text = payload.get("text", "")
            source = payload.get("source", "")
            if text:
                contexts.append(text)
                sources.add(source)

        return {"contexts": contexts, "sources": list(sources)}