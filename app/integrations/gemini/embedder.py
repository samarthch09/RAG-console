"""Gemini embeddings over the native REST API.

The native batchEmbedContents call is used instead of Gemini's OpenAI-compatible
endpoint because only the native one takes `taskType` (documents and questions
are embedded differently, which is what the model was trained for) and
`outputDimensionality` (768 keeps vectors small on a free Qdrant cluster).

Free-tier keys are rate limited, so batches are kept small and 429/5xx answers
are retried with backoff, honouring Retry-After when Google sends one."""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import httpx

from app.core.config import get_settings
from app.rag.embedding import normalise

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
_RETRYABLE = {429, 500, 502, 503, 504}
# Waits longer than this are not worth holding an upload open for: the free tier's
# daily quota (1,000 embedded texts a day per model) answers 429 with a delay of hours.
_MAX_WAIT = 90.0


class GeminiEmbeddingError(RuntimeError):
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
        res = self._post(f"{API_ROOT}/{model}:batchEmbedContents", body)
        vectors = [e["values"] for e in res.get("embeddings", [])]
        if len(vectors) != len(texts) or any(len(v) != self.dim for v in vectors):
            raise GeminiEmbeddingError("Gemini returned the wrong number or size of vectors")
        # Google: vectors below the full 3072 dimensions are not unit length; normalise them.
        return [normalise(v) for v in vectors]

    def _post(self, url: str, body: dict) -> dict:
        if self._client is None:
            self._client = httpx.Client(timeout=60)
        client = self._client
        delay = 2.0
        for attempt in range(self._max_retries + 1):
            res = client.post(url, json=body, headers={"x-goog-api-key": self._api_key})
            if res.status_code == 200:
                return res.json()
            if res.status_code not in _RETRYABLE or attempt == self._max_retries:
                # The key travels in a header, so the error text cannot contain it.
                raise GeminiEmbeddingError(f"Gemini embeddings failed: HTTP {res.status_code} {res.text[:300]}")
            wait = _retry_after(res) or delay
            if wait > _MAX_WAIT:
                raise GeminiEmbeddingError(
                    f"Gemini quota used up; it resets in about {wait / 3600:.1f} h "
                    "(the free tier embeds 1,000 texts a day)")
            self._sleep(wait)
            delay = min(delay * 2, 60.0)
        raise AssertionError("unreachable")


def _retry_after(res: httpx.Response) -> float | None:
    """Seconds to wait, from the Retry-After header or Google's RetryInfo detail ("67816s")."""
    value = res.headers.get("retry-after")
    if not value:
        try:
            details = res.json().get("error", {}).get("details", [])
        except ValueError:
            details = []
        value = next((d["retryDelay"] for d in details if isinstance(d, dict) and "retryDelay" in d), None)
    try:
        return float(str(value).removesuffix("s")) if value else None
    except ValueError:
        return None
