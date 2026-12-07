# ADR 0004 — Evaluation framework

## Status
Accepted — Milestone 4.

## Context
M3 made retrieval configurable (dense / sparse / hybrid, optional rerank) but gave
no way to tell whether a change helps. Without measurement, "hybrid is better" or
"reranking improves precision" are guesses.

## Decision
- **Metrics** (`app/evaluation/metrics.py`): standard binary-relevance IR metrics
  (Recall@k, Precision@k, Hit@k, MRR, nDCG@k) and offline answer metrics (token
  F1 against a reference answer, citation precision/recall against the labelled
  chunks, and `lexical_support`, the share of answer sentences whose content words
  appear in the cited evidence). `lexical_support` is a **proxy** for faithfulness,
  not a judgement of meaning; a model-based judge plugs in behind `FaithfulnessJudge`.
- **Runner** (`app/evaluation/runner.py`): scores one `EvalConfig` against a list of
  cases, using the pipeline's now-public `retrieve()` and `compose()` stages so
  retrieval is measured separately from generation. Results are aggregated overall
  and per question type, with latency p50/p95.
- **Offline baselines** (`app/evaluation/baselines.py`): a character-n-gram hashed
  vector retriever and an extractive answerer, so the benchmark and CI run with no
  API keys. The hashed retriever is a lexical-fuzzy baseline, **not** a semantic
  embedding model; `--embedder openai` swaps in real embeddings.
- **Benchmark** (`benchmarks/halcyon-handbook`): 26 chunks, 36 hand-labelled
  questions (12 keyword, 16 paraphrase, 8 multi-hop) over a fictional handbook.
- **Persistence + API**: datasets, runs and one `evaluation_results` row per question
  are stored per workspace in Postgres. Editors create datasets and start runs;
  any member reads. Workspace and dataset ownership are checked on every route, and
  cross-tenant access returns 404. A run that raises is stored as `failed` with the
  error, not lost.

## Results (offline, hashed n-gram dense baseline)

| config | recall@1 | recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| sparse (BM25) | 0.681 | 0.903 | 0.812 | 0.825 |
| dense | 0.653 | 0.875 | 0.801 | 0.798 |
| hybrid (RRF) | 0.681 | 0.931 | 0.831 | 0.843 |
| hybrid + lexical rerank (Jaccard, M3) | 0.583 | 0.806 | 0.698 | 0.718 |
| hybrid + lexical rerank (coverage blend, fixed) | 0.708 | 0.931 | 0.850 | 0.861 |

Full output, including per-type recall and answer metrics: [docs/eval/results.md](../eval/results.md).

**Finding — the lexical reranker hurts.** Reranking drops recall@5 from 0.931 to
0.806, almost all on paraphrase questions (0.875 → 0.625). Two causes, both visible
in the per-question results:
1. It *replaces* the fusion score instead of combining with it, so the ordering that
   two retrievers agreed on is thrown away.
2. Jaccard divides by `|query ∪ chunk|`, so short chunks sharing one common word beat
   longer chunks that actually answer the question (q28 promoted the pagination
   chunk `api-03` over the canary-rollback chunk `dep-02`).

### Fix
The reranker now scores `0.7 * retrieval_prior + 0.3 * query_coverage`, where
`query_coverage` is the share of the query's content words (stopwords removed)
present in the chunk, and `retrieval_prior` is the incoming fusion score min-max
normalised over the candidates. Coverage does not penalise long chunks, and the
prior keeps the order the retrievers agreed on.

Variants measured before choosing (same benchmark, hybrid retrieval):

| reranker | recall@1 | recall@5 | MRR | paraphrase recall@5 |
|---|---:|---:|---:|---:|
| none | 0.681 | 0.931 | 0.831 | 0.875 |
| Jaccard (old) | 0.583 | 0.806 | 0.698 | 0.625 |
| coverage only | 0.708 | 0.931 | 0.847 | 0.875 |
| blend, coverage weight 0.2 / 0.3 / 0.5 | 0.708 | 0.931 | 0.850 | 0.875 |
| blend, coverage weight 0.7 | 0.708 | 0.931 | 0.847 | 0.875 |

Most of the improvement comes from replacing Jaccard with coverage; the blend
adds a little MRR. Results are flat across weights 0.2–0.5, so 0.3 was picked
without tuning to this dataset. The gain over no reranking is one question at
rank 1 (1/36 ≈ 0.028), which is within noise for a benchmark this size: the
honest claim is "no longer harmful, possibly slightly helpful".

Guards: a unit test built from the real q28 case fails on the old Jaccard
reranker and passes on the new one, and the benchmark test requires reranked
recall@5 and MRR to be at least those of plain hybrid.

### Cross-encoder reranking
`CrossEncoderReranker` (`app/integrations/crossencoder`, `cross-encoder/ms-marco-MiniLM-L-6-v2`
via sentence-transformers, CPU) sits behind the same interface. Choose it with
`RERANKER=cross-encoder` for the API or `--reranker cross-encoder` for the CLI;
it needs `requirements/rerank.txt`.

**It first produced a false result.** The first benchmark run showed numbers
*identical* to plain hybrid on every question. The model was returning NaN for
every pair. NaN compares false against everything, so sorting kept the incoming
order and the reranker became a silent no-op. Cause: the weights are memory-mapped
from the safetensors file at a misaligned address (`data_ptr() % 64 == 2`), and with
torch 2.15 on macOS 14 the CPU matmul returns NaN for that buffer; a copied tensor
computes correctly. (Torch's Apple-GPU backend crashed outright on the same machine,
so the reranker defaults to `device="cpu"`.) Fixes:
1. `realign_parameters()` copies misaligned weights into aligned memory after load.
2. The reranker raises on any non-finite score, so this can never pass silently again.
3. An opt-in test (`INDEX_RUN_MODEL_TESTS=1`) runs the real model; it fails
   without fix 1 and passes with it.

Results by candidate pool size (hybrid retrieval, top 5; p50 latency on a laptop CPU):

| reranker | pool | recall@1 | recall@5 | MRR | paraphrase recall@5 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| none | 10 | 0.681 | 0.931 | 0.831 | 0.875 | 2 |
| lexical | 10 | 0.708 | 0.931 | 0.850 | 0.875 | 2 |
| cross-encoder | 5 | 0.778 | 0.903 | 0.875 | 0.812 | 28 |
| **cross-encoder** | **10** | **0.833** | **0.958** | **0.919** | **0.938** | **41** |
| cross-encoder | 20 | 0.833 | 1.000 | 0.931 | 1.000 | 75 |

At a pool of 10 the cross-encoder puts five more questions at rank 1 than no
reranking, well beyond the one-question noise level, and most of the gain is on
paraphrase questions, which is what a cross-encoder is for. The perfect recall@5 at
pools of 20+ is partly an artefact of the 26-chunk corpus (the pool is most of the
corpus), so it should not be quoted as a general result. Full CLI output (pool 40):
[docs/eval/results-cross-encoder.md](../eval/results-cross-encoder.md).

Decision: the API stays on `lexical` by default so the base image does not need
torch; `RERANKER=cross-encoder` with `RERANK_CANDIDATE_K=10` is the recommended
setting where ~40 ms extra latency per query is acceptable.

## Limitations
- 36 questions is small: one question moves recall@5 by about 0.03. The numbers are a
  regression signal and a way to compare configurations, not a claim about real
  enterprise corpora.
- Extractive answers copy source sentences, so their faithfulness of 1.0 is
  trivially true; answer metrics become informative once the LLM answerer is
  evaluated (needs an API key).
- API runs execute synchronously in the request. Moving them onto the durable job
  queue is needed before large datasets.
- API eval runs filter retrieval by `workspace_id`, and chunks without that tag are
  never returned, so runs fail closed. Live ingestion does not tag chunks with a
  workspace yet, so API runs against the live index return no results until it does;
  `/chat` itself is still unscoped (tracked separately).

## Verification
`python -m pytest -q`: 72 tests plus 1 opt-in real-model test (62 at the M4 commit; the rest came with the reranker fixes). Added for M4: hand-computed metric values (nDCG,
MRR, F1, support), runner and config validation, dataset label validation, a
regression floor on the shipped benchmark (hybrid recall@5 >= 0.90 and >= each
single retriever), and API tests for the full create → run → drill-down flow,
duplicate names (409), invalid payloads (422), viewer read-only (403), cross-tenant
isolation (404), and failed-run recording.

## Amendment (M5)
Uploaded chunks now carry `workspace_id`, and `/chat` is scoped to a workspace, so
API runs score the same hybrid pipeline users query. Items still name relevant
chunks by id; for uploaded documents those are chunk UUIDs.
