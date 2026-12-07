from __future__ import annotations

from pydantic import BaseModel, Field


class Citation(BaseModel):
    chunk_id: str
    document_id: str | None = None
    filename: str | None = None
    page_number: int | None = None
    snippet: str | None = None
    score: float | None = None


class RetrievalMeta(BaseModel):
    mode: str
    top_k: int
    candidates: int
    reranked: bool
    latency_ms: int | None = None


class Usage(BaseModel):
    model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


class AnswerResult(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    evidence_sufficient: bool = True
    retrieval: RetrievalMeta
    usage: Usage = Field(default_factory=Usage)
