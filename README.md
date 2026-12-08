# Index — Knowledge Intelligence Platform

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?style=flat-square&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Qdrant](https://img.shields.io/badge/Qdrant-vector--search-DC244C?style=flat-square)](https://qdrant.tech/)

> Ask questions of your organisation's documents and get answers grounded in cited
> passages, with retrieval quality that is measured rather than assumed.

**Index** is a multi-tenant retrieval-augmented generation (RAG) platform: JWT auth
with organisation/workspace isolation, document upload into per-workspace indexes, a
hybrid retrieval engine (BM25 in Postgres + vector search in Qdrant + Reciprocal Rank
Fusion, with optional cross-encoder reranking), grounded answers with validated
citations and SSE streaming, a web UI, and an evaluation framework that scores every
retrieval configuration against labelled questions, including 40 over the real
Kubernetes documentation.

---

## Table of Contents

- [What is in this repository](#what-is-in-this-repository)
- [Results](#results)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Evaluation](#evaluation)
- [Deployment](#deployment)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Design Decisions](#design-decisions)
- [Known Limitations](#known-limitations)
- [License](#license)

---

## What is in this repository

Two applications share one codebase:

| | **Platform API** (`app/`) | **Console** (`main.py`) |
|---|---|---|
| Purpose | Multi-tenant RAG platform | Single-user PDF upload and Q&A with a web UI |
| Port | `8001` | `8000` |
| State | PostgreSQL (12 tables, Alembic) + Qdrant | Qdrant |
| Auth | JWT access/refresh, rotation, revocation, RBAC | none |
| Retrieval | Hybrid: BM25 in Postgres + dense in Qdrant + RRF, reranking, citation validation | Dense cosine |
| Work queue | synchronous (uploads, evaluation runs) | Inngest durable steps |
| UI | `/` (sign-in, workspaces, upload, cited chat, evaluations) | `/` |

The console is the original project and still works as-is. The platform API is the
rebuild; endpoints move into it incrementally.

---

## Results

### Real corpus: Kubernetes documentation

185 pages of the Kubernetes *Concepts* docs (3,133 chunks) uploaded through the API,
and 40 questions (22 keyword, 18 paraphrased) whose answers are pinned to a passage by
file and quote ([questions](benchmarks/kubernetes-concepts/questions.json)). Measured
through the live platform: Postgres, Qdrant and the evaluation API, top 5.

**With real embeddings** (Cohere `embed-v4.0`, 1024 dimensions; free trial key):

| retrieval configuration | recall@1 | recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| keyword, BM25 in Postgres | 0.113 | 0.600 | 0.298 | 0.366 |
| dense, Cohere embeddings | **0.375** | 0.700 | **0.512** | **0.551** |
| hybrid (RRF) | 0.275 | **0.725** | 0.458 | 0.511 |
| hybrid + lexical rerank | 0.325 | 0.700 | 0.507 | 0.543 |

By question type (recall@5 / MRR):

| | keyword (22) | paraphrase (18) |
|---|---:|---:|
| keyword, BM25 | 0.636 / 0.346 | 0.556 / 0.240 |
| dense, Cohere | **0.864 / 0.651** | 0.500 / 0.342 |
| hybrid (RRF) | 0.818 / 0.528 | **0.611 / 0.372** |
| hybrid + lexical rerank | 0.818 / 0.636 | 0.556 / 0.349 |

**With the offline hashing embedder** (no key; lexical-fuzzy vectors, not semantic):

| retrieval configuration | recall@1 | recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| keyword, Postgres `ts_rank_cd` (before) | 0.075 | 0.300 | 0.150 | 0.184 |
| keyword, BM25 in Postgres | 0.113 | 0.600 | 0.298 | 0.366 |
| dense (offline hashed n-gram embeddings) | 0.225 | 0.537 | 0.333 | 0.382 |
| hybrid (RRF) | 0.200 | 0.613 | 0.376 | 0.434 |
| hybrid + lexical rerank | 0.275 | 0.637 | 0.426 | 0.478 |

- **The real corpus found a bug the small benchmark couldn't.** Postgres' built-in
  `ts_rank_cd` has no inverse document frequency, so a match on "pod" (in a thousand
  chunks) counted as much as one on "PodDisruptionBudget". Keyword recall@5 was 0.30 and
  pulled hybrid *below* dense alone. Scoring with BM25 over the stored tsvectors doubled
  it. About 35 ms per keyword query at this size.
- **Real embeddings lift dense retrieval most** (recall@5 0.537 → 0.700, MRR 0.333 →
  0.512), and almost all of it on keyword questions, where the embedding model also
  understands terms like "PodDisruptionBudget". Paraphrased questions remain the hard
  half: dense finds the answer in the top 5 only half the time.
- **Hybrid finds the most answers, but ranks them worse than dense.** It has the best
  recall@5 and is the best mode on paraphrased questions, yet RRF gives the weaker
  keyword ranking an equal vote, which pushes the right passage down from first place
  (MRR 0.512 → 0.458). The lexical reranker wins some of that back but not all. Both
  point at the next step: a cross-encoder reranker or weighted fusion, measured on
  this set.
- Dense queries take about 400 ms (p50), almost all of it the embedding API call;
  keyword queries take about 35 ms.
- Reproduce with [Real corpus](#real-corpus) below.

### Small benchmark: fictional handbook

Measured offline on the shipped benchmark: 36 hand-labelled questions (keyword,
paraphrase and multi-hop) over a fictional company handbook. Reproduce with
`python -m app.evaluation.cli benchmarks/halcyon-handbook`.

| retrieval configuration | recall@1 | recall@5 | MRR |
|---|---:|---:|---:|
| sparse (BM25) | 0.681 | 0.903 | 0.812 |
| dense (offline hashed n-gram baseline) | 0.653 | 0.875 | 0.801 |
| hybrid (RRF) | 0.681 | 0.931 | 0.831 |
| hybrid + lexical rerank | 0.708 | 0.931 | 0.850 |
| **hybrid + cross-encoder rerank** (pool of 10) | **0.833** | **0.958** | **0.919** |

- Hybrid fusion beats either retriever alone.
- The cross-encoder gives the largest gain, mostly on paraphrased questions, for
  about 40 ms per query on CPU.
- Measuring caught two bugs before they shipped: a Jaccard reranker that *lowered*
  recall@5 to 0.806, and a cross-encoder silently returning NaN scores that looked
  like "no improvement". Both are written up in
  [ADR-0004](docs/adr/0004-evaluation-framework.md).

Both benchmarks are small (one question moves recall@5 by 0.025 to 0.03): use them to
compare configurations and catch regressions, not as claims about other corpora.

---

## Architecture

```
 browser / API client
          │  JWT
          ▼
 ┌─────────────────────────────────────────────────────────────┐
 │ FastAPI platform (app/main.py)          web UI served at /  │
 │ auth · workspaces · documents · chat · evaluations          │
 │ RBAC + tenant isolation (every query filtered by workspace) │
 └───────┬──────────────────────────────────────┬──────────────┘
         │ upload: extract → chunk → embed      │ ask
         ▼                                      ▼
 ┌───────────────────────┐   ┌─────────────────────────────────────┐
 │ PostgreSQL            │   │ retrieve ───────▶ rerank ─▶ answer  │
 │ users, orgs, roles    │──▶│ BM25 (Postgres) ┐   lexical  Gemini │
 │ documents, chunks     │   │                 ├ RRF  or     + [n] │
 │ + tsvector per chunk  │   │ dense (Qdrant) ─┘   cross-   cited  │
 │ eval datasets, runs   │   │                     encoder         │
 └───────────────────────┘   └──────────────────────▲──────────────┘
 ┌───────────────────────┐                          │
 │ Qdrant: one point per │──────────────────────────┘
 │ chunk (id = chunk id) │
 └───────────────────────┘
```

- **PostgreSQL** is the source of truth for application state and also runs keyword
  search (BM25 over a stored tsvector per chunk). **Qdrant** holds only vectors; a
  point's id is its chunk's id, so both retrievers return the same ids for fusion
  ([ADR-0001](docs/adr/0001-backend-foundation.md), [ADR-0003](docs/adr/0003-rag-engine.md)).
- **Uploads never leave orphaned vectors.** Chunks are written, vectors upserted, then
  the transaction commits; if anything fails the document's vectors are deleted and it
  is marked failed with the stage and error.
- **Tenant isolation** is enforced in request dependencies: a caller who is not a
  member of an organisation gets `404` (not `403`), so other tenants' existence is not
  revealed ([ADR-0002](docs/adr/0002-auth-rbac.md)).
- **The RAG pipeline** is built from dependency-injected stages, each testable offline
  ([ADR-0003](docs/adr/0003-rag-engine.md)). Every citation the model returns is
  checked against the chunks actually retrieved; unknown or ungrounded ones are dropped.

---

## Quick Start

### Docker

```bash
cp .env.example .env    # add free COHERE_API_KEY and GEMINI_API_KEY; or EMBEDDER=hashing GENERATOR=extractive
docker compose up --build postgres qdrant api-v2
python scripts/smoke.py http://localhost:8001   # end-to-end check: upload, ask, isolation, delete
```

- Platform web UI: http://localhost:8001 (sign up, create a workspace, upload, ask)
- Platform API docs: http://localhost:8001/docs (migrations run on start-up)
- Console: http://localhost:8000 (`docker compose up` without service names starts it too)
- Postgres is published on host port **5433**, so it doesn't clash with a local one.

### Local

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements/dev.txt
cp .env.example .env          # set COHERE_API_KEY, GEMINI_API_KEY and DATABASE_URL

docker run -p 6333:6333 qdrant/qdrant           # vector store
alembic upgrade head                            # create the schema in Postgres
uvicorn app.main:app --port 8001 --reload       # platform API + web UI at /
```

No key at all? `EMBEDDER=hashing GENERATOR=extractive` runs the whole platform
offline: lexical-fuzzy vectors and answers that quote the best-matching sentence.
Good enough to see every part working, not to judge answer quality.

The console additionally needs the Inngest dev server:

```bash
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest
uvicorn main:app --port 8000 --reload
```

---

## Configuration

All configuration is read from environment variables; [.env.example](.env.example) lists them.

| Variable | Used by | Purpose | Default |
|---|---|---|---|
| `COHERE_API_KEY` | platform | Embeddings with the default `EMBEDDER=cohere` (free trial key) | required for `cohere` |
| `GEMINI_API_KEY` | platform | Answers with the default `GENERATOR=gemini` (free key from Google AI Studio) | required for `gemini` |
| `OPENAI_API_KEY` | both | The console, and the platform with `EMBEDDER`/`GENERATOR=openai` | unset |
| `QDRANT_URL` / `QDRANT_API_KEY` | both | Vector store | `http://localhost:6333` |
| `ENVIRONMENT` | platform | `development`, `test` or a deployed name | `development` |
| `JWT_SECRET` | platform | Token signing key; must be ≥ 32 bytes outside development (start-up fails otherwise) | dev-only value |
| `DATABASE_URL` | platform | Postgres URL. A plain `postgresql://…` (as Neon gives you) is fine: the driver-specific URLs are derived from it | local Postgres |
| `SYNC_DATABASE_URL` | platform | Only to override the derived sync URL (Alembic, keyword search) | derived |
| `REGISTRATION_OPEN` | platform | `false` closes sign-up; add accounts with `scripts/add_member.py` | `true` |
| `EMBEDDER` | platform | `cohere`, `gemini`, `openai` or `hashing` (offline, deterministic, weak) | `cohere` |
| `GENERATOR` | platform | `gemini`, `openai` or `extractive` (offline, quotes sentences) | `gemini` |
| `COHERE_EMBED_MODEL` / `COHERE_EMBED_DIM` | platform | Cohere embedding model and vector size (256, 512, 1024 or 1536) | `embed-v4.0` / `1024` |
| `GEMINI_EMBED_MODEL` / `GEMINI_EMBED_DIM` | platform | Gemini embedding model and vector size (768, 1536 or 3072) | `gemini-embedding-001` / `768` |
| `GEMINI_EMBED_BATCH` | platform | Passages per embedding request; small keeps under free-tier limits | `16` |
| `GEMINI_CHAT_MODEL` | platform | Gemini model for answers | `gemini-3.5-flash-lite` |
| `EMBED_MODEL` / `EMBED_DIM` | platform | OpenAI embedding model and its vector size | `text-embedding-3-small` / `1536` |
| `QDRANT_COLLECTION` | platform | Collection for uploaded chunks; its vector size must match the embedder | `index_chunks` |
| `RERANKER` | platform | `none`, `lexical` or `cross-encoder` | `lexical` |
| `RERANK_CANDIDATE_K` | platform | How many retrieved chunks the reranker scores | `10` |
| `CORS_ORIGINS` | platform | Comma-separated allowed origins | `*` |
| `MAX_UPLOAD_MB` | both | Upload size limit | `25` |
| `INNGEST_SIGNING_KEY` / `INNGEST_EVENT_KEY` | console | Set only in production (Inngest Cloud) | unset |

The cross-encoder needs `pip install -r requirements/rerank.txt` (pulls in PyTorch);
the model loads at start-up so no request pays the download cost.

---

## API Reference

Every response uses one envelope: `{"data": ...}` on success,
`{"error": {"code", "message", "details"?}}` on failure. Interactive docs are served at
`/docs`.

### Platform API (`/api/v1`)

| Method | Path | Access |
|---|---|---|
| `POST` | `/auth/register` | public unless `REGISTRATION_OPEN=false`; creates the user, an organisation and an owner membership |
| `POST` | `/auth/login` | public |
| `POST` | `/auth/refresh` | refresh token; issues a new pair and revokes the old refresh token |
| `POST` | `/auth/logout` | revokes the refresh token |
| `GET` | `/auth/me` | signed in |
| `GET` | `/organizations` | signed in; only the caller's organisations |
| `GET` / `POST` | `/organizations/{org}/workspaces` | member / editor |
| `GET` / `POST` | `/organizations/{org}/workspaces/{ws}/documents` | member / editor; upload is multipart PDF, TXT or MD |
| `GET` / `DELETE` | `…/documents/{doc}` | member / editor; status, chunk count, and the failure stage and error if any |
| `POST` | `/organizations/{org}/workspaces/{ws}/chat` | member; grounded answer with citations, searching only this workspace |
| `POST` | `…/chat/stream` | member; SSE events `sources`, `token`…, `done` (with citations parsed from `[n]` markers) |
| `GET` / `POST` | `/organizations/{org}/workspaces/{ws}/evaluations/datasets` | member / editor; items name relevant passages by chunk id or by `{"filename", "quote"}` |
| `GET` / `POST` | `…/datasets/{dataset}/runs` | member / editor; a run scores retrieval (and answers if `generate`) |
| `GET` | `…/datasets/{dataset}/runs/{run}` | member; summary plus one result per question |
| `GET` | `/health` | public |

```bash
curl -s -X POST localhost:8001/api/v1/auth/register -H 'Content-Type: application/json' \
  -d '{"email":"ada@example.com","password":"a-long-password","full_name":"Ada","organization_name":"Acme"}'

WS=localhost:8001/api/v1/organizations/$ORG/workspaces/$WORKSPACE
curl -s -X POST $WS/documents -H "Authorization: Bearer $TOKEN" -F file=@handbook.pdf

curl -s -X POST $WS/chat -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"question":"How fast must a SEV1 be escalated?","top_k":5}'
```

### Console API (`/api`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Backend and Qdrant status |
| `GET` | `/api/stats` | Chunk count, indexed documents, vector dimension |
| `POST` | `/api/ingest` | Multipart PDF upload; chunk, embed and index |
| `POST` | `/api/query` | `{"question", "top_k"}` → answer with cited sources |

---

## Evaluation

[`app/evaluation/`](app/evaluation) scores any pipeline configuration on a labelled
dataset:

- **Retrieval:** Recall@k, Precision@k, Hit@k, MRR, nDCG@k.
- **Answers:** token F1 against a reference answer, citation precision and recall
  against the labelled chunks, and a lexical faithfulness proxy (share of answer
  sentences supported by the cited evidence).
- **Breakdowns** by question type, plus latency p50/p95. A metric that only exists for
  some questions (e.g. F1 needs a reference answer) reports its own count.

Through the API, datasets and runs are stored per workspace with one row per question,
so a bad score can be traced to the exact questions and retrieved chunks. Runs only
retrieve chunks tagged with their own workspace.

```bash
python -m app.evaluation.cli benchmarks/halcyon-handbook                       # offline, no keys
python -m app.evaluation.cli benchmarks/halcyon-handbook --reranker cross-encoder
python -m app.evaluation.cli benchmarks/halcyon-handbook --embedder openai      # real embeddings
```

Full output: [docs/eval/results.md](docs/eval/results.md) and
[docs/eval/results-cross-encoder.md](docs/eval/results-cross-encoder.md).

### Real corpus

Evaluation items can name the passage that answers them by file and an exact quote
instead of a chunk id. The server resolves them to the matching chunks when the
dataset is created and rejects quotes it cannot find, so a typo fails loudly instead
of scoring zero.

```bash
# the Kubernetes Concepts docs at a pinned commit (CC BY 4.0, not committed here)
git clone --filter=blob:none --sparse https://github.com/kubernetes/website.git k8s-website
git -C k8s-website checkout 91e8a7cbcdccfc9139b4fcd967b16710e3fb7f50
git -C k8s-website sparse-checkout set content/en/docs/concepts
python scripts/prepare_k8s_corpus.py k8s-website corpus/kubernetes

# upload it, create the 40-question dataset, run every retrieval mode
# (with COHERE_API_KEY set, about 4 minutes for the 3,133 chunks)
INDEX_EMAIL=you@example.com INDEX_PASSWORD='...' \
  python scripts/load_corpus.py http://localhost:8001 corpus/kubernetes \
    --workspace kubernetes --dataset benchmarks/kubernetes-concepts/questions.json
```

---

## Deployment

[render.yaml](render.yaml) deploys the platform to Render's free plan, with Postgres on
Neon and vectors on Qdrant Cloud (both free tiers). [docs/deploy.md](docs/deploy.md)
walks through it: accounts, secrets, the smoke test, loading the corpus, closing sign-up
and creating a read-only demo login. [docs/demo-script.md](docs/demo-script.md) is a
three-minute walkthrough for recording a demo.

---

## Project Structure

```
app/
├── api/v1/            routes (auth, organizations, documents, chat, evaluations), dependencies, providers
├── core/              config, security (hashing, JWT), logging, errors, response envelope
├── db/  models/       async SQLAlchemy session, 12-table data model
├── migrations/        Alembic (verified on PostgreSQL 16, round-tripped in CI)
├── ingestion/         text extraction (PDF pages, Markdown sections) and chunking for uploads
├── rag/               chunking, embedding, retrieval (Postgres full-text, BM25, RRF, hybrid), reranking, generation, pipeline
├── evaluation/        metrics, runner, offline baselines, benchmark CLI
├── integrations/      Cohere, Gemini, OpenAI, Qdrant and cross-encoder adapters
├── services/ repositories/
└── web/               the platform web UI (one static page, served at /)
benchmarks/halcyon-handbook/   small labelled benchmark (corpus + questions)
benchmarks/kubernetes-concepts/ 40 questions over the Kubernetes docs (answers pinned by quote)
scripts/                       start-platform, smoke test, corpus prep and loading, add_member
docs/adr/                      architecture decision records
docs/eval/                     benchmark results
docs/deploy.md  docs/demo-script.md
main.py  data_loader.py  vector_db.py  frontend/   the original console
tests/                         unit + integration (SQLite, in-memory Qdrant), console tests
```

---

## Testing

```bash
pip install -r requirements/dev.txt
python -m pytest -q
```

The suite runs with no network and no API keys: an in-memory SQLite database for the
API, qdrant-client's in-memory engine for the vector-store adapters, and offline
baselines for retrieval. It includes a regression floor on the benchmark (hybrid must
reach recall@5 ≥ 0.90 and reranking must not do worse than plain hybrid).

Keyword search runs in Postgres, so its tests need a real database at `alembic upgrade head`;
they are skipped unless one is given:

```bash
# e.g. a database in the compose Postgres: docker compose exec postgres createdb -U index index_test
INDEX_TEST_DATABASE_URL=postgresql+psycopg://index:index@localhost:5433/index_test python -m pytest -q
```

[CI](.github/workflows/ci.yml) runs on every push and pull request: it starts Postgres 16,
applies, rolls back and re-applies the migrations, checks they match the models
(`alembic check`), then runs the whole suite including the Postgres tests.

One test runs the real cross-encoder model and is opt-in, because it downloads it:

```bash
INDEX_RUN_MODEL_TESTS=1 python -m pytest -q tests/unit/rag/test_reranking.py
```

---

## Design Decisions

Each major decision is recorded with its context, the alternatives and how it was verified:

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-backend-foundation.md) | Modular `app/` package; PostgreSQL for state, Qdrant for vectors only |
| [0002](docs/adr/0002-auth-rbac.md) | JWT access/refresh with rotation and revocation; RBAC; 404 for other tenants |
| [0003](docs/adr/0003-rag-engine.md) | Composable RAG engine: hybrid retrieval, reranking, validated citations, SSE |
| [0004](docs/adr/0004-evaluation-framework.md) | Evaluation framework, benchmark, and the reranker findings |

---

## Known Limitations

- **Ingestion runs inside the upload request.** Large PDFs hold the request open; a
  retry-safe background worker is planned (M8). If Qdrant fails during cleanup of a
  failed upload, the job error records it, but nothing sweeps those vectors yet.
- **Datasets resolve their quotes once, at creation.** Re-uploading a document gives
  its chunks new ids, so recreate the dataset after the corpus changes.
- **Keyword search recomputes document frequencies on every query** (one index lookup
  per query word). Fine at thousands of chunks; caching them per workspace is M10 work.
- **The free deployment** has 512 MB of memory (no cross-encoder) and sleeps when
  idle, so the first request after a while takes about 30 seconds.
- **The console (`/api`) and the platform (`/api/v1`) have separate indexes.** Documents
  uploaded to one are not searchable from the other.
- **Evaluation runs execute inside the request**, which is fine for small datasets;
  large ones should move to the job queue.
- **Answer-quality metrics** in the offline benchmark use an extractive baseline;
  meaningful numbers need the LLM answerer and an API key.

---

## License

[MIT](LICENSE)
