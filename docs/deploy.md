# Deploying Index

The platform runs as one Docker service on Render, with Postgres on Neon and vectors
on Qdrant Cloud, and embeddings and answers come from Google's Gemini API. All four have
free tiers, so the demo costs nothing to run.

You create the accounts and paste in the secrets. Nothing secret goes in the repo.

## 1. Gemini

In [Google AI Studio](https://aistudio.google.com), click *Get API key* and create one.
No card is needed. The free tier is rate limited rather than billed: if the demo gets
busy, requests are refused, not charged. Two things to know:

- Google may use what you send on the free tier to improve its products, so only
  upload public documents (the Kubernetes docs are).
- The free tier embeds **1,000 chunks a day** (each chunk is one request, even in a
  batch). The Kubernetes docs are about 3,100 chunks, so loading them takes four days:
  run the loader once a day and it skips what is already indexed and retries what
  failed. When the day's quota is gone, uploads fail at once with the time until it
  resets. Short per-minute limits are retried automatically.

## 2. Postgres on Neon

1. Create a project in the region closest to where you'll run Render (e.g. AWS
   US West (Oregon) or Frankfurt).
2. Copy the **direct** connection string, not the pooled one. The pooler runs in
   transaction mode, which breaks asyncpg's prepared statements. It looks like
   `postgresql://user:password@ep-....neon.tech/neondb?sslmode=require&channel_binding=require`.

Paste it unchanged: the app derives the asyncpg and psycopg URLs from it.

## 3. Qdrant Cloud

Create a free cluster in the same region, then copy its URL
(`https://<id>.<region>.cloud.qdrant.io:6333`) and create an API key for it.
The app creates the `index_chunks_gemini768` collection and its payload indexes on first upload.

## 4. Render

1. *New → Blueprint*, and pick this repository. Render reads [render.yaml](../render.yaml).
2. Fill in `DATABASE_URL`, `QDRANT_URL`, `QDRANT_API_KEY` and `GEMINI_API_KEY`.
   `JWT_SECRET` is generated for you.
3. Deploy. The start script applies the migrations, then serves on `$PORT`.
   The service is up when `https://<name>.onrender.com/api/v1/health` returns `ok`.

Free services sleep after 15 minutes idle; the first request after that takes ~30 s.

## 5. Check it, load the corpus, close sign-up

Sign-up starts closed. Open it while you set up:

1. In Render, set `REGISTRATION_OPEN=true` (it redeploys).
2. Run the smoke test. It registers two throwaway users and checks upload, cited
   answers, streaming, tenant isolation and delete:

   ```bash
   python scripts/smoke.py https://<name>.onrender.com
   ```

3. Load the Kubernetes corpus into your own account and run the evaluation
   (see the README's *Real corpus* section for building `corpus/kubernetes`):

   ```bash
   INDEX_EMAIL=you@example.com INDEX_PASSWORD='...' \
     python scripts/load_corpus.py https://<name>.onrender.com corpus/kubernetes \
       --workspace kubernetes --dataset benchmarks/kubernetes-concepts/questions.json
   ```

4. Set `REGISTRATION_OPEN=false` again.

## 6. A read-only demo account

Viewers can ask questions and browse documents and evaluation results, but cannot
upload, delete or start evaluation runs. Create one from your machine against the
Neon database. Find your organization's slug in the output if you get it wrong:

```bash
DATABASE_URL='postgresql://...neon.tech/neondb?sslmode=require' MEMBER_PASSWORD='...' \
  python scripts/add_member.py demo@example.com <your-org-slug> viewer
```

Share that login with the demo link.

## Limits of this setup

- 512 MB of memory: the cross-encoder reranker (PyTorch) does not fit, so the
  deployment uses the lexical reranker.
- Uploads are processed inside the request. Fine for documents of a few MB; a
  background worker comes in M8.
- One instance, so no zero-downtime deploys: a redeploy drops in-flight requests.
