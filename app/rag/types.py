from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ChunkSpec:
    text: str
    chunk_index: int
    page_number: int | None = None
    section_title: str | None = None
    char_start: int | None = None
    char_end: int | None = None


@dataclass
class RetrievedChunk:
    id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)
