"""Builds the live RAG pipeline. Adapters are imported inside the builder so the
module graph stays importable offline; tests override get_pipeline."""
from __future__ import annotations

from functools import lru_cache

from app.rag.pipeline import RagPipeline


@lru_cache
def _build_pipeline() -> RagPipeline:
    from app.core.config import get_settings
    from app.integrations.openai.answerer import OpenAIAnswerer
    from app.integrations.qdrant.dense_retriever import QdrantDenseRetriever
    from app.rag.reranking.factory import build_reranker
    from app.rag.retrieval.base import HybridRetriever

    retriever = HybridRetriever(dense=QdrantDenseRetriever(), sparse=None)
    return RagPipeline(retriever=retriever, generator=OpenAIAnswerer(),
                       reranker=build_reranker(get_settings().reranker))


def get_pipeline() -> RagPipeline:
    return _build_pipeline()


@lru_cache
def get_embedder():
    from app.core.config import get_settings
    settings = get_settings()
    if settings.embedder == "hashing":
        from app.rag.embedding import HashingEmbedder
        return HashingEmbedder()
    from app.integrations.openai.embedder import OpenAIEmbedder
    return OpenAIEmbedder()


@lru_cache
def get_chunk_store():
    from qdrant_client import QdrantClient

    from app.core.config import get_settings
    from app.integrations.qdrant.chunk_store import QdrantChunkStore
    settings = get_settings()
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30)
    return QdrantChunkStore(client, settings.qdrant_collection, get_embedder().dim)
