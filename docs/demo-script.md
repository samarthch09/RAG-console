# Demo video script (about 3 minutes)

For a screen recording of the deployed app with the Kubernetes corpus loaded.
Record at 1080p with the browser zoomed to 125%, and keep the terminal font large.
Each beat lists what's on screen and roughly what to say; use your own words.

## 0:00 – The problem (15 s)
**Screen:** the sign-in page.
**Say:** "Index is a multi-tenant RAG platform. Teams upload their documents and get
answers that cite the exact passage, and every workspace's data stays separate.
I'll show it on the 185-page Kubernetes Concepts documentation."

## 0:15 – Documents (25 s)
**Screen:** sign in → *Documents* tab with 185 indexed pages. Drop in one new
Markdown file and watch it go to *indexed*.
**Say:** "An upload is extracted, chunked, embedded and written to Postgres and
Qdrant in one step. If any part fails, its vectors are removed and the document
is marked failed with the stage and the error, so the two stores never disagree."

## 0:40 – Asking (45 s)
**Screen:** *Chat* → ask "How do I limit how many replicas can be down during a node drain?"
Let the answer stream. Click a `[1]` marker to open the cited passage.
**Say:** "Retrieval is hybrid: BM25 keyword search in Postgres plus vector search in
Qdrant, fused with reciprocal rank fusion and reranked. The answer streams with
numbered citations, and a citation the model makes up isn't shown as a source."
**Then:** switch the mode to *keyword* and ask "What is the default NodePort range?"
to show an exact-term question.

## 1:25 – Isolation (20 s)
**Screen:** create a workspace "Empty" and ask the same question there → "Nothing in
this workspace matches".
**Say:** "Every search is filtered by workspace in both stores, and a search without
a workspace filter is refused outright. Another organization gets a 404, not a 403,
so it can't even learn a workspace exists."

## 1:45 – Measuring it (50 s)
**Screen:** *Evaluations* → the 40-question Kubernetes dataset → runs table
(keyword, dense, hybrid, hybrid + rerank) → open one run → per-question results
with hits highlighted.
**Say:** "Each question points at the passage that answers it, so retrieval is
measured, not eyeballed. That's how I found a real bug: Postgres' built-in ranking
has no IDF, so on this corpus keyword recall@5 was 0.30. Reimplementing it as BM25
over the stored tsvectors took it to 0.60, and hybrid is now better than either
retriever on its own."

## 2:35 – How it's built (20 s)
**Screen:** the README architecture diagram, then the green GitHub Actions run.
**Say:** "FastAPI with async SQLAlchemy, Postgres for metadata and keyword search,
Qdrant for vectors, JWT auth with refresh-token rotation and role-based access.
CI runs the migrations both ways and about 130 tests against a real Postgres."

## 2:55 – Close (5 s)
**Say:** "The code, the benchmarks and how to run it are linked below."

## Before recording
- Wake the Render service a minute early (free services sleep).
- Sign in as the owner, not the viewer, so uploads work on camera.
- Use the numbers from your own latest evaluation run if they differ from the ones above.
