"""Configurable chunking strategies that preserve offsets + section metadata."""
from __future__ import annotations

import re

from app.rag.types import ChunkSpec

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def fixed_size(text: str, size: int = 1000, overlap: int = 200) -> list[ChunkSpec]:
    if size <= 0:
        raise ValueError("size must be > 0")
    step = max(1, size - overlap)
    out: list[ChunkSpec] = []
    i = 0
    idx = 0
    while i < len(text):
        piece = text[i : i + size]
        if piece.strip():
            out.append(ChunkSpec(text=piece, chunk_index=idx, char_start=i, char_end=i + len(piece)))
            idx += 1
        i += step
    return out


def recursive(text: str, size: int = 1000, overlap: int = 200,
              separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ")) -> list[ChunkSpec]:
    """Split on the coarsest separator that yields pieces <= size, recursively."""
    def _split(segment: str) -> list[str]:
        if len(segment) <= size:
            return [segment]
        for sep in separators:
            if sep and sep in segment:
                parts, buf = [], ""
                for token in segment.split(sep):
                    candidate = token if not buf else buf + sep + token
                    if len(candidate) <= size:
                        buf = candidate
                    else:
                        if buf:
                            parts.append(buf)
                        buf = token
                if buf:
                    parts.append(buf)
                result: list[str] = []
                for p in parts:
                    result.extend(_split(p) if len(p) > size else [p])
                return result
        return [segment[i : i + size] for i in range(0, len(segment), max(1, size - overlap))]

    pieces = [p for p in _split(text) if p.strip()]
    return [ChunkSpec(text=p, chunk_index=i) for i, p in enumerate(pieces)]


def sentence_aware(text: str, max_chars: int = 1000) -> list[ChunkSpec]:
    sentences = _SENTENCE_RE.split(text)
    out: list[ChunkSpec] = []
    buf, idx = "", 0
    for s in sentences:
        candidate = s if not buf else buf + " " + s
        if len(candidate) <= max_chars:
            buf = candidate
        else:
            if buf.strip():
                out.append(ChunkSpec(text=buf, chunk_index=idx))
                idx += 1
            buf = s
    if buf.strip():
        out.append(ChunkSpec(text=buf, chunk_index=idx))
    return out


def section_aware(text: str, max_chars: int = 1500) -> list[ChunkSpec]:
    """Split on markdown headings, keeping the section title on each chunk."""
    out: list[ChunkSpec] = []
    idx = 0
    current_title: str | None = None
    buf: list[str] = []

    def _flush():
        nonlocal idx, buf
        body = "\n".join(buf).strip()
        if body:
            for piece in sentence_aware(body, max_chars):
                out.append(ChunkSpec(text=piece.text, chunk_index=idx, section_title=current_title))
                idx += 1
        buf = []

    for line in text.splitlines():
        m = _HEADING_RE.match(line.strip())
        if m:
            _flush()
            current_title = m.group(2).strip()
        else:
            buf.append(line)
    _flush()
    return out


STRATEGIES = {
    "fixed": fixed_size,
    "recursive": recursive,
    "sentence": sentence_aware,
    "section": section_aware,
}


def chunk(text: str, strategy: str = "recursive", **kwargs) -> list[ChunkSpec]:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy '{strategy}'; choose from {sorted(STRATEGIES)}")
    return STRATEGIES[strategy](text, **kwargs)
