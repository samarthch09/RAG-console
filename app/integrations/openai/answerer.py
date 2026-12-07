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
    def __init__(self):
        self._settings = get_settings()

    def _client(self):
        from openai import OpenAI  # lazy
        return OpenAI(api_key=self._settings.openai_api_key)

    def _messages(self, question: str, contexts: list[RetrievedChunk]):
        block = build_context_block(contexts)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{block}\n\nQuestion: {question}\n\n{_JSON_INSTRUCTION}"},
        ]

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> dict:
        res = self._client().chat.completions.create(
            model=self._settings.chat_model, temperature=0.2,
            response_format={"type": "json_object"}, messages=self._messages(question, contexts),
        )
        parsed = json.loads(res.choices[0].message.content)
        usage = getattr(res, "usage", None)
        parsed["usage"] = {
            "model": self._settings.chat_model,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
        }
        return parsed

    def generate_stream(self, question: str, contexts: list[RetrievedChunk]):
        stream = self._client().chat.completions.create(
            model=self._settings.chat_model, temperature=0.2, stream=True,
            # Plain prose with [n] markers: the JSON prompt would stream raw JSON to the user.
            messages=[{"role": "system", "content": STREAM_SYSTEM_PROMPT},
                      {"role": "user", "content": f"Sources:\n{build_numbered_context(contexts)}"
                                                  f"\n\nQuestion: {question}"}],
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
