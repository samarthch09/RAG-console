"""Run the benchmark matrix offline and print/write a comparison table.

    python -m app.evaluation.cli benchmarks/halcyon-handbook [--embedder openai] [--out docs/eval]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.evaluation.baselines import EMBEDDERS, ExtractiveAnswerer, VectorRetriever
from app.evaluation.dataset import load_cases, load_corpus, validate
from app.evaluation.runner import EvalConfig, EvalReport, render_markdown, run_eval
from app.rag.pipeline import RagPipeline
from app.rag.reranking.lexical import LexicalReranker
from app.rag.retrieval.base import HybridRetriever
from app.rag.retrieval.bm25 import BM25

DEFAULT_MATRIX = [
    EvalConfig(name="sparse (BM25)", mode="sparse"),
    EvalConfig(name="dense", mode="dense"),
    EvalConfig(name="hybrid (RRF)", mode="hybrid"),
    EvalConfig(name="hybrid + rerank", mode="hybrid", rerank=True),
    EvalConfig(name="hybrid + extractive answer", mode="hybrid", generate=True),
]


def make_reranker(name: str):
    if name == "lexical":
        return LexicalReranker()
    if name == "cross-encoder":
        from app.integrations.crossencoder.reranker import CrossEncoderReranker  # optional dependency
        return CrossEncoderReranker()
    raise ValueError(f"unknown reranker {name!r}")


def build_offline_pipeline(corpus, embedder: str = "hashed-ngram", reranker: str = "lexical") -> RagPipeline:
    dense = VectorRetriever(corpus, EMBEDDERS[embedder])
    return RagPipeline(retriever=HybridRetriever(dense=dense, sparse=BM25(corpus)),
                       generator=ExtractiveAnswerer(), reranker=make_reranker(reranker))


def run_benchmark(bench_dir: Path, embedder: str = "hashed-ngram",
                  matrix: list[EvalConfig] | None = None, reranker: str = "lexical") -> list[EvalReport]:
    corpus = load_corpus(bench_dir / "corpus.jsonl")
    cases = load_cases(bench_dir / "questions.jsonl")
    errors = validate(corpus, cases)
    if errors:
        raise ValueError("invalid benchmark: " + "; ".join(errors))
    pipeline = build_offline_pipeline(corpus, embedder, reranker)
    return [run_eval(pipeline, cases, cfg) for cfg in (matrix or DEFAULT_MATRIX)]


def render_report(reports: list[EvalReport], bench: str, embedder: str, reranker: str = "lexical") -> str:
    n = reports[0].summary["n"] if reports else 0
    parts = [f"## Benchmark: `{bench}` ({n} questions, dense embedder: `{embedder}`, reranker: `{reranker}`)", "",
             render_markdown(reports), "", "### Recall@5 by question type", ""]
    types = sorted({t for r in reports for t in r.by_type})
    parts.append("| config | " + " | ".join(types) + " |")
    parts.append("|---|" + "---:|" * len(types))
    for r in reports:
        parts.append(f"| {r.config.name} | " + " | ".join(
            f"{r.by_type[t].get('recall@5', 0):.3f}" for t in types) + " |")
    gen = [r for r in reports if r.config.generate]
    if gen:
        parts += ["", "### Answer quality", "",
                  render_markdown(gen, ("answer_f1", "citation_precision", "citation_recall", "faithfulness"))]
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("benchmark", type=Path, help="directory containing corpus.jsonl and questions.jsonl")
    p.add_argument("--embedder", choices=sorted(EMBEDDERS), default="hashed-ngram")
    p.add_argument("--reranker", choices=["lexical", "cross-encoder"], default="lexical",
                   help="cross-encoder needs `pip install sentence-transformers` and downloads a model")
    p.add_argument("--out", type=Path, help="write results.md and results.json here")
    args = p.parse_args(argv)

    reports = run_benchmark(args.benchmark, args.embedder, reranker=args.reranker)
    md = render_report(reports, args.benchmark.name, args.embedder, args.reranker)
    print(md)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results.md").write_text(md, encoding="utf-8")
        (args.out / "results.json").write_text(
            json.dumps([r.to_dict() for r in reports], indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
