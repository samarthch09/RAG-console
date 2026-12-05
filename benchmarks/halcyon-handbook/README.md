# Halcyon handbook benchmark

A small, hand-labelled retrieval benchmark over a **fictional** company handbook
(Halcyon is made up; all policies are invented for this benchmark).

- `corpus.jsonl`: 26 chunks from 9 documents (incident runbook, on-call, deploys,
  security, data, API reference, people handbook, expenses).
- `questions.jsonl`: 36 questions, each labelled with the chunk ids that answer it
  and a reference answer, in three types:
  - `keyword` (12): uses the exact terms or identifiers in the source (`HX-4012`, `Ledgerly`).
  - `paraphrase` (16): asks the same thing in different words ("main carer" vs "primary caregiver").
  - `multi-hop` (8): needs one or two chunks combined, or several facts from one chunk.

It is deliberately small so it can be read and checked by hand. Treat the
numbers it produces as a regression signal and for comparing configurations, not
as a claim about performance on real enterprise corpora.

Run it:

    python -m app.evaluation.cli benchmarks/halcyon-handbook
