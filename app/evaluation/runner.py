"""Scores a RagPipeline configuration against labelled cases.

Retrieval is always measured. With `generate=True` the generator runs on the
retrieved chunks and answer metrics (token F1, citation precision/recall,
faithfulness) are added. Results are plain dicts so they persist as JSON.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Sequence

from app.evaluation import metrics as M
from app.evaluation.dataset import EvalCase
from app.rag.pipeline import RagPipeline


@dataclass
class EvalConfig:
    name: str
    mode: str = "hybrid"          # hybrid | dense | sparse
    top_k: int = 5
    candidate_k: int = 40
    rerank: bool = False
    generate: bool = False
    # metadata filter applied to every retrieval, e.g. {"workspace_id": "..."} for tenant scoping
    filters: dict | None = None

    def __post_init__(self):
        if self.mode not in ("hybrid", "dense", "sparse"):
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.top_k < 1 or self.candidate_k < self.top_k:
            raise ValueError("need 1 <= top_k <= candidate_k")


@dataclass
class EvalReport:
    config: EvalConfig
    summary: dict
    by_type: dict
    items: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"config": asdict(self.config), "summary": self.summary, "by_type": self.by_type,
                "items": self.items}


def evaluate_case(pipeline: RagPipeline, case: EvalCase, cfg: EvalConfig, ks: Sequence[int],
                  judge: M.FaithfulnessJudge) -> dict:
    started = time.perf_counter()
    chunks, reranked = pipeline.retrieve(case.question, top_k=cfg.top_k, candidate_k=cfg.candidate_k,
                                         mode=cfg.mode, filters=cfg.filters, rerank=cfg.rerank)
    retrieved = [c.id for c in chunks]
    row: dict = {"case_id": case.id, "type": case.type, "retrieved_ids": retrieved,
                 **M.retrieval_scores(retrieved, case.relevant_ids, ks)}
    if cfg.generate:
        result = pipeline.compose(case.question, chunks, mode=cfg.mode, top_k=cfg.top_k,
                                  reranked=reranked, started=started)
        cited = [c.chunk_id for c in result.citations]
        by_id = {c.id: c.text for c in chunks}
        row.update({
            "answer": result.answer,
            "cited_ids": cited,
            "evidence_sufficient": result.evidence_sufficient,
            "citation_precision": M.citation_precision(cited, case.relevant_ids),
            "citation_recall": M.citation_recall(cited, case.relevant_ids),
            "faithfulness": judge.score(case.question, result.answer, [by_id[c] for c in cited if c in by_id]),
        })
        if case.expected_answer:
            row["answer_f1"] = M.token_f1(result.answer, case.expected_answer)
    row["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return row


def run_eval(pipeline: RagPipeline, cases: Sequence[EvalCase], cfg: EvalConfig,
             ks: Sequence[int] = (1, 3, 5), judge: M.FaithfulnessJudge | None = None) -> EvalReport:
    judge = judge or M.LexicalSupportJudge()
    ks = [k for k in ks if k <= cfg.top_k] or [cfg.top_k]
    items = [evaluate_case(pipeline, c, cfg, ks, judge) for c in cases]
    by_type: dict[str, dict] = {}
    for t in sorted({row["type"] for row in items}):
        by_type[t] = M.aggregate([row for row in items if row["type"] == t])
    return EvalReport(config=cfg, summary=M.aggregate(items), by_type=by_type, items=items)


DEFAULT_COLUMNS = ("recall@1", "recall@5", "mrr", "ndcg@5", "latency_p50_ms")


def render_markdown(reports: Sequence[EvalReport], columns: Sequence[str] = DEFAULT_COLUMNS) -> str:
    cols = [c for c in columns if any(c in r.summary for r in reports)]
    lines = ["| config | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for r in reports:
        cells = []
        for c in cols:
            v = r.summary.get(c)
            cells.append("–" if v is None else (f"{v:.2f}" if c.endswith("_ms") else f"{v:.3f}"))
        lines.append(f"| {r.config.name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
