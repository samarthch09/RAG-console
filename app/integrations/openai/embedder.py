"""OpenAI embeddings (lazy import, batched)."""
from __future__ import annotations

from typing import Sequence

from app.core.config import get_settings

_BATCH = 128


class OpenAIEmbedder:
    def __init__(self, model: str | None = None, dim: int | None = None):
        s = get_settings()
        self.model = model or s.embed_model
        self.dim = dim or s.embed_dim
        self.name = f"openai-{self.model}"
        self._api_key = s.openai_api_key
        self._client = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self._client is None:
            from openai import OpenAI  # lazy
            self._client = OpenAI(api_key=self._api_key)
        out: list[list[float]] = []
        for i in range(0, len(texts), _BATCH):
            res = self._client.embeddings.create(model=self.model, input=list(texts[i:i + _BATCH]))
            out.extend(d.embedding for d in res.data)
        return out
