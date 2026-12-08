"""Grounded answerer backed by an OpenAI chat model (lazy import)."""
from __future__ import annotations

import json

from app.core.config import get_settings
from app.rag.generation.generator import (
    STREAM_SYSTEM_PROMPT, SYSTEM_PROMPT, build_context_block, build_numbered_context,
)
from app.rag.types import RetrievedChunk

_JSON_INSTRUCTION = (
    'Return JSON: {"answer": str, "evidence_sufficient": bool, '
    '"citations": [{"chunk_id": str, "snippet": str}]}. '
    "Only cite chunk_ids present in the context."
)


class OpenAIAnswerer:
    """Any OpenAI-compatible chat endpoint: OpenAI itself, or Gemini via `for_gemini()`."""

    def __init__(self, *, api_key: str | None = None, model: str | None = None, base_url: str | None = None):
        s = get_settings()
        self._api_key = api_key or s.openai_api_key
        self._model = model or s.chat_model
        self._base_url = base_url

    @classmethod
    def for_gemini(cls) -> OpenAIAnswerer:
        s = get_settings()
        return cls(api_key=s.gemini_api_key, model=s.gemini_chat_model, base_url=s.gemini_openai_base_url)

    def _client(self):
        from openai import OpenAI  # lazy
        # Bounded: a busy free-tier model should fail the request, not hang it for minutes.
        return OpenAI(api_key=self._api_key, base_url=self._base_url, timeout=60, max_retries=2)

    def _messages(self, question: str, contexts: list[RetrievedChunk]):
        block = build_context_block(contexts)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{block}\n\nQuestion: {question}\n\n{_JSON_INSTRUCTION}"},
        ]

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> dict:
        res = self._client().chat.completions.create(
            model=self._model, temperature=0.2,
            response_format={"type": "json_object"}, messages=self._messages(question, contexts),
        )
        parsed = json.loads(res.choices[0].message.content)
        usage = getattr(res, "usage", None)
        parsed["usage"] = {
            "model": self._model,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
        }
        return parsed

    def generate_stream(self, question: str, contexts: list[RetrievedChunk]):
        stream = self._client().chat.completions.create(
            model=self._model, temperature=0.2, stream=True,
            # Plain prose with [n] markers: the JSON prompt would stream raw JSON to the user.
            messages=[{"role": "system", "content": STREAM_SYSTEM_PROMPT},
                      {"role": "user", "content": f"Sources:\n{build_numbered_context(contexts)}"
                                                  f"\n\nQuestion: {question}"}],
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
