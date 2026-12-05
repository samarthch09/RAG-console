from pathlib import Path

import pytest

from app.evaluation.baselines import ExtractiveAnswerer, VectorRetriever, hashed_ngram_embed
from app.evaluation.cli import main, render_report, run_benchmark
from app.evaluation.dataset import EvalCase, case_from_dict, load_cases, load_corpus, validate
from app.evaluation.runner import EvalConfig, render_markdown, run_eval
from app.rag.generation.citations import validate_citations
from app.rag.pipeline import RagPipeline
from app.rag.reranking.lexical import LexicalReranker
from app.rag.retrieval.base import HybridRetriever
from app.rag.retrieval.bm25 import BM25
from app.rag.types import RetrievedChunk

BENCH = Path(__file__).resolve().parents[3] / "benchmarks" / "halcyon-handbook"

CORPUS = [
    RetrievedChunk("c1", "Escalate a SEV1 incident to the incident commander within 15 minutes.", 0, {}),
    RetrievedChunk("c2", "Annual leave is 25 days per year. Unused days are forfeited.", 0, {}),
    RetrievedChunk("c3", "Error HX-4012 means the request signature has expired.", 0, {}),
]


def _pipeline():
    return RagPipeline(retriever=HybridRetriever(dense=VectorRetriever(CORPUS, hashed_ngram_embed),
                                                 sparse=BM25(CORPUS)),
                       generator=ExtractiveAnswerer(), reranker=LexicalReranker())


def test_hashed_embedding_is_deterministic_and_normalised():
    a, b = hashed_ngram_embed(["signature expired"]), hashed_ngram_embed(["signature expired"])
    assert a == b
    assert sum(v * v for v in a[0]) == pytest.approx(1.0)


def test_vector_retriever_ranks_fuzzy_match_first():
    hits = VectorRetriever(CORPUS, hashed_ngram_embed).search("escalating sev1 incidents", top_k=2)
    assert hits[0].id == "c1"


def test_extractive_answer_cites_grounded_snippets():
    raw = ExtractiveAnswerer().generate("how many days of annual leave", [CORPUS[1], CORPUS[0]])
    assert "25 days" in raw["answer"]
    kept, dropped = validate_citations(raw["citations"], [CORPUS[1], CORPUS[0]])
    assert [c["chunk_id"] for c in kept][0] == "c2" and not dropped


def test_run_eval_retrieval_and_answer_metrics():
    cases = [EvalCase("q1", "What does HX-4012 mean?", {"c3"}, "The request signature has expired.", "keyword"),
             EvalCase("q2", "How long to escalate a SEV1?", {"c1"}, "Within 15 minutes.", "paraphrase")]
    report = run_eval(_pipeline(), cases, EvalConfig(name="t", top_k=2, generate=True))
    assert report.summary["n"] == 2
    assert report.summary["recall@1"] == 1.0 and report.summary["mrr"] == 1.0
    assert "recall@5" not in report.summary          # ks above top_k are dropped
    assert set(report.by_type) == {"keyword", "paraphrase"}
    row = report.items[0]
    assert row["retrieved_ids"][0] == "c3" and row["citation_precision"] > 0
    assert 0 <= row["faithfulness"] <= 1 and "answer_f1" in row
    assert "| t |" in render_markdown([report])


def test_rerank_flag_controls_reranker():
    pipe = _pipeline()
    _, reranked = pipe.retrieve("SEV1", top_k=2, rerank=False)
    assert reranked is False
    _, reranked = pipe.retrieve("SEV1", top_k=2, rerank=True)
    assert reranked is True


def test_config_validation():
    with pytest.raises(ValueError):
        EvalConfig(name="x", mode="magic")
    with pytest.raises(ValueError):
        EvalConfig(name="x", top_k=10, candidate_k=5)


def test_dataset_validation_catches_bad_labels():
    errors = validate(CORPUS, [EvalCase("q1", "?", {"c1", "missing"}), EvalCase("q1", "?", {"c2"})])
    assert any("unknown relevant ids" in e for e in errors)
    assert any("duplicate case id" in e for e in errors)
    with pytest.raises(ValueError):
        case_from_dict({"id": "q", "question": "x", "relevant_ids": []})


def test_shipped_benchmark_is_well_formed():
    corpus, cases = load_corpus(BENCH / "corpus.jsonl"), load_cases(BENCH / "questions.jsonl")
    assert validate(corpus, cases) == []
    assert len(corpus) == 26 and len(cases) == 36
    assert {c.type for c in cases} == {"keyword", "paraphrase", "multi-hop"}


def test_benchmark_regression_floor():
    """Guards against retrieval regressions on the shipped benchmark. Floors sit a
    little below the measured values (see docs/eval/results.md)."""
    reports = {r.config.name: r for r in run_benchmark(BENCH)}
    hybrid = reports["hybrid (RRF)"].summary
    assert hybrid["recall@5"] >= 0.90 and hybrid["mrr"] >= 0.80
    # fusion should be at least as good as either retriever alone
    assert hybrid["recall@5"] >= reports["sparse (BM25)"].summary["recall@5"]
    assert hybrid["recall@5"] >= reports["dense"].summary["recall@5"]
    # reranking must not lose relevant chunks from the top 5 (it did before ADR-0004's fix)
    reranked = reports["hybrid + rerank"].summary
    assert reranked["recall@5"] >= hybrid["recall@5"] and reranked["mrr"] >= hybrid["mrr"]
    assert "Answer quality" in render_report(list(reports.values()), "b", "hashed-ngram")


def test_cli_writes_outputs(tmp_path, capsys):
    assert main([str(BENCH), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "results.md").read_text().startswith("## Benchmark")
    assert (tmp_path / "results.json").exists()
    assert "hybrid (RRF)" in capsys.readouterr().out
