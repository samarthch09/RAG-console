"""Benchmark dataset format (JSONL) and loaders.

A benchmark directory holds:
  corpus.jsonl     {"id", "document_id", "text", "section"?}
  questions.jsonl  {"id", "question", "relevant_ids": [...], "expected_answer"?, "type"?}
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from app.rag.types import RetrievedChunk


@dataclass
class EvalCase:
    id: str
    question: str
    relevant_ids: set[str]
    expected_answer: str | None = None
    type: str = "general"
    meta: dict = field(default_factory=dict)


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: invalid JSON ({exc.msg})") from exc
    return rows


def load_corpus(path: Path) -> list[RetrievedChunk]:
    return [RetrievedChunk(id=r["id"], text=r["text"], score=0.0,
                           metadata={"document_id": r.get("document_id"), "section": r.get("section")})
            for r in _read_jsonl(path)]


def case_from_dict(r: dict) -> EvalCase:
    if not r.get("question") or not r.get("relevant_ids"):
        raise ValueError(f"case {r.get('id')!r} needs a question and at least one relevant id")
    return EvalCase(id=str(r.get("id")), question=r["question"], relevant_ids=set(map(str, r["relevant_ids"])),
                    expected_answer=r.get("expected_answer"), type=r.get("type", "general"))


def load_cases(path: Path) -> list[EvalCase]:
    return [case_from_dict(r) for r in _read_jsonl(path)]


def validate(corpus: list[RetrievedChunk], cases: list[EvalCase]) -> list[str]:
    """Return labelling errors: duplicate ids and relevant ids missing from the corpus."""
    errors = []
    ids = [c.id for c in corpus]
    if len(ids) != len(set(ids)):
        errors.append("duplicate chunk ids in corpus")
    known = set(ids)
    seen = set()
    for case in cases:
        if case.id in seen:
            errors.append(f"duplicate case id {case.id}")
        seen.add(case.id)
        missing = case.relevant_ids - known
        if missing:
            errors.append(f"case {case.id}: unknown relevant ids {sorted(missing)}")
    return errors
