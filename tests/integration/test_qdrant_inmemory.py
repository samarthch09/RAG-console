"""Runs the Qdrant adapters against qdrant-client's real in-memory engine (no server,
no mocks), so API changes in the client library break a test instead of production."""
import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.integrations.qdrant.dense_retriever import QdrantDenseRetriever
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


def test_dense_retriever_ranks_and_filters_by_payload(client):
    client.create_collection("docs", vectors_config=VectorParams(size=3, distance=Distance.COSINE))
    client.upsert("docs", points=[
        PointStruct(id=1, vector=VECS["leave"], payload={"text": "leave", "source": "a", "workspace_id": "w1"}),
        PointStruct(id=2, vector=[0.9, 0.1, 0.0], payload={"text": "leave2", "source": "b", "workspace_id": "w2"}),
        PointStruct(id=3, vector=VECS["deploy"], payload={"text": "deploy", "source": "c", "workspace_id": "w1"}),
    ])
    retriever = QdrantDenseRetriever(client=client, embed=_fake_embed)
    hits = retriever.search("leave", top_k=2)
    assert [h.id for h in hits] == ["1", "2"] and hits[0].metadata["document_id"] == "a"
    scoped = retriever.search("leave", top_k=3, filters={"workspace_id": "w2"})
    assert [h.id for h in scoped] == ["2"]
