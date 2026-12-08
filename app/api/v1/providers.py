"""Builds the live RAG pipeline and its stores. Adapters are imported inside the
builders so the module graph stays importable offline; tests override these
dependencies."""
from __future__ import annotations

from functools import lru_cache

from app.rag.pipeline import RagPipeline


@lru_cache
def get_embedder():
    from app.core.config import get_settings
    embedder = get_settings().embedder
    if embedder == "hashing":
        from app.rag.embedding import HashingEmbedder
        return HashingEmbedder()
    if embedder == "cohere":
        from app.integrations.cohere.embedder import CohereEmbedder
        return CohereEmbedder()
    if embedder == "gemini":
        from app.integrations.gemini.embedder import GeminiEmbedder
        return GeminiEmbedder()
    from app.integrations.openai.embedder import OpenAIEmbedder
    return OpenAIEmbedder()


@lru_cache
def get_chunk_store():
    from qdrant_client import QdrantClient

    from app.core.config import get_settings
    from app.integrations.qdrant.chunk_store import QdrantChunkStore
    settings = get_settings()
    # No version probe at construction: building the pipeline must not touch the network.
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30,
                          check_compatibility=False)
    return QdrantChunkStore(client, settings.qdrant_collection, get_embedder().dim)


@lru_cache
def _build_pipeline() -> RagPipeline:
    """Hybrid search over the platform's stores: Qdrant vectors + Postgres full-text,
    fused with RRF. Both halves refuse searches without a workspace_id filter."""
    from app.core.config import get_settings
    from app.db.session import get_sync_engine
    from app.integrations.qdrant.chunk_store import StoreDenseRetriever
    from app.rag.reranking.factory import build_reranker
    from app.rag.retrieval.base import HybridRetriever
    from app.rag.retrieval.postgres_keyword import PostgresKeywordRetriever

    settings = get_settings()
    if settings.generator == "extractive":
        from app.rag.generation.extractive import ExtractiveAnswerer
        generator = ExtractiveAnswerer()
    elif settings.generator == "gemini":
        from app.integrations.openai.answerer import OpenAIAnswerer
        generator = OpenAIAnswerer.for_gemini()
    else:
        from app.integrations.openai.answerer import OpenAIAnswerer
        generator = OpenAIAnswerer()
    retriever = HybridRetriever(dense=StoreDenseRetriever(get_chunk_store(), get_embedder()),
                                sparse=PostgresKeywordRetriever(get_sync_engine()))
    return RagPipeline(retriever=retriever, generator=generator, reranker=build_reranker(settings.reranker))


def get_pipeline() -> RagPipeline:
    return _build_pipeline()
