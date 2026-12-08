"""Gemini embeddings over the native REST API.

The native batchEmbedContents call is used instead of Gemini's OpenAI-compatible
endpoint because only the native one takes `taskType` (documents and questions
are embedded differently, which is what the model was trained for) and
`outputDimensionality` (768 keeps vectors small on a free Qdrant cluster).

Free-tier keys are rate limited, so batches are kept small; app.integrations.http_retry
retries short rate limits and gives up at once on a spent daily quota."""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import httpx

from app.core.config import get_settings
from app.integrations.http_retry import EmbeddingAPIError, post_json
from app.rag.embedding import normalise

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"


class GeminiEmbeddingError(EmbeddingAPIError):
    pass


class GeminiEmbedder:
    def __init__(self, *, api_key: str | None = None, model: str | None = None, dim: int | None = None,
                 batch_size: int | None = None, max_retries: int = 8,
                 client: httpx.Client | None = None, sleep: Callable[[float], None] = time.sleep):
        s = get_settings()
        self.model = model or s.gemini_embed_model
        self.dim = dim or s.gemini_embed_dim
        self.batch_size = batch_size or s.gemini_embed_batch
        self.name = f"gemini-{self.model}-{self.dim}"
        self._api_key = api_key or s.gemini_api_key
        self._max_retries = max_retries
        self._client = client
        self._sleep = sleep

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages for indexing."""
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a search question (a different task type from the passages)."""
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def _embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        if not self._api_key:
            raise GeminiEmbeddingError("GEMINI_API_KEY is not set")
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._batch(list(texts[i:i + self.batch_size]), task_type))
        return out

    def _batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        model = f"models/{self.model}"
        body = {"requests": [{"model": model, "content": {"parts": [{"text": t}]},
                              "taskType": task_type, "outputDimensionality": self.dim} for t in texts]}
        if self._client is None:
            self._client = httpx.Client(timeout=60)
        # The free tier's daily quota (1,000 texts a day) answers 429 with a delay of
        # hours; post_json gives up on those at once instead of retrying.
        res = post_json(self._client, f"{API_ROOT}/{model}:batchEmbedContents", body,
                        {"x-goog-api-key": self._api_key}, provider="Gemini",
                        max_retries=self._max_retries, sleep=self._sleep,
                        error=GeminiEmbeddingError)
        vectors = [e["values"] for e in res.get("embeddings", [])]
        if len(vectors) != len(texts) or any(len(v) != self.dim for v in vectors):
            raise GeminiEmbeddingError("Gemini returned the wrong number or size of vectors")
        # Google: vectors below the full 3072 dimensions are not unit length; normalise them.
        return [normalise(v) for v in vectors]
