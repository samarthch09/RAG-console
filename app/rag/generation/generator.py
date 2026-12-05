from __future__ import annotations

from typing import Protocol

from app.rag.types import RetrievedChunk


class LLMAnswerer(Protocol):
    def generate(self, question: str, contexts: list[RetrievedChunk]) -> dict:
        """Return {"answer": str, "citations": [ {chunk_id, snippet?} ], "usage": {...}}."""
        ...


def build_context_block(contexts: list[RetrievedChunk]) -> str:
    lines = []
    for c in contexts:
        page = c.metadata.get("page_number")
        tag = f"[chunk_id={c.id}" + (f" page={page}]" if page is not None else "]")
        lines.append(f"{tag}\n{c.text}")
    return "\n\n".join(lines)


SYSTEM_PROMPT = (
    "You answer strictly from the provided context. Cite each supporting chunk by its "
    "chunk_id. If the context is insufficient, say so explicitly and set the answer "
    "accordingly rather than guessing."
)


class StreamingLLMAnswerer(Protocol):
    def generate_stream(self, question: str, contexts: list[RetrievedChunk]):
        """Yield answer text fragments (tokens)."""
        ...
