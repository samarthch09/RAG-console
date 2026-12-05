## Benchmark: `halcyon-handbook` (36 questions, dense embedder: `hashed-ngram`, reranker: `lexical`)

| config | recall@1 | recall@5 | mrr | ndcg@5 | latency_p50_ms |
|---|---:|---:|---:|---:|---:|
| sparse (BM25) | 0.681 | 0.903 | 0.812 | 0.825 | 0.05 |
| dense | 0.653 | 0.875 | 0.801 | 0.798 | 1.95 |
| hybrid (RRF) | 0.681 | 0.931 | 0.831 | 0.843 | 2.01 |
| hybrid + rerank | 0.708 | 0.931 | 0.850 | 0.861 | 2.24 |
| hybrid + extractive answer | 0.681 | 0.931 | 0.831 | 0.843 | 2.14 |

### Recall@5 by question type

| config | keyword | multi-hop | paraphrase |
|---|---:|---:|---:|
| sparse (BM25) | 1.000 | 0.938 | 0.812 |
| dense | 1.000 | 0.812 | 0.812 |
| hybrid (RRF) | 1.000 | 0.938 | 0.875 |
| hybrid + rerank | 1.000 | 0.938 | 0.875 |
| hybrid + extractive answer | 1.000 | 0.938 | 0.875 |

### Answer quality

| config | answer_f1 | citation_precision | citation_recall | faithfulness |
|---|---:|---:|---:|---:|
| hybrid + extractive answer | 0.310 | 0.542 | 0.792 | 1.000 |
