"""Runs the Qdrant adapters against qdrant-client's real in-memory engine (no server,
no mocks), so API changes in the client library break a test instead of production."""
import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

import uuid

from app.integrations.qdrant.chunk_store import ChunkPoint, QdrantChunkStore, StoreDenseRetriever
from vector_db import QdrantStorage

VECS = {"leave": [1.0, 0.0, 0.0], "deploy": [0.0, 1.0, 0.0], "security": [0.0, 0.0, 1.0]}


def _fake_embed(texts):
    return [VECS[t] for t in texts]


@pytest.fixture
def client():
    return QdrantClient(":memory:")


def test_storage_upsert_search_stats_and_sources(client):
    store = QdrantStorage(collection="docs", dim=3, client=client)
    store.upsert([1, 2], [VECS["leave"], VECS["deploy"]],
                 [{"text": "25 days of annual leave", "source": "handbook.pdf"},
                  {"text": "deploy freeze on Fridays", "source": "deploys.pdf"}])
    found = store.search(VECS["leave"], top_k=1)
    assert found == {"contexts": ["25 days of annual leave"], "sources": ["handbook.pdf"]}
    stats = store.stats()
    assert stats["points_count"] == 2 and stats["dim"] == 3 and "vectors_count" in stats
    assert store.list_sources() == ["deploys.pdf", "handbook.pdf"]
    assert store.health() is True


class _FakeEmbedder:
    dim = 3

    def embed(self, texts):
        return _fake_embed(texts)


def test_dense_retriever_is_scoped_to_one_workspace(client):
    store = QdrantChunkStore(client, "chunks", 3)
    w1, w2, doc = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    ids = [uuid.uuid4() for _ in range(3)]
    store.upsert([
        ChunkPoint(ids[0], VECS["leave"], w1, doc, 0, "leave", filename="a.md"),
        ChunkPoint(ids[1], [0.9, 0.1, 0.0], w2, doc, 1, "leave2"),
        ChunkPoint(ids[2], VECS["deploy"], w1, doc, 2, "deploy"),
    ])
    retriever = StoreDenseRetriever(store, _FakeEmbedder())
    hits = retriever.search("leave", top_k=3, filters={"workspace_id": str(w1)})
    assert [h.id for h in hits] == [str(ids[0]), str(ids[2])]
    assert hits[0].metadata["filename"] == "a.md" and hits[0].metadata["chunk_index"] == 0
    assert [h.id for h in retriever.search("leave", 3, {"workspace_id": str(w2)})] == [str(ids[1])]
    with pytest.raises(ValueError):
        retriever.search("leave", 3, None)
    store.delete_document(doc)
    assert store.count() == 0


def test_store_refuses_a_collection_of_another_size(client):
    QdrantChunkStore(client, "chunks", 3).ensure_collection()
    from app.integrations.qdrant.chunk_store import CollectionMismatchError
    with pytest.raises(CollectionMismatchError):
        QdrantChunkStore(client, "chunks", 5).ensure_collection()
