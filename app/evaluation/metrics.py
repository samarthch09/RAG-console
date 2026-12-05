"""Retrieval and answer-quality metrics.

Retrieval metrics take a ranked list of retrieved ids and the set of relevant ids
(binary relevance). All are standard IR definitions:

- recall@k     = |relevant ∩ top-k| / |relevant|
- precision@k  = |relevant ∩ top-k| / k
- hit@k        = 1 if any relevant id is in the top-k
- MRR          = 1 / rank of the first relevant id (0 if none)
- nDCG@k       = DCG@k / IDCG@k with gain 1 for relevant, log2(rank+1) discount

Answer metrics are deterministic and offline. `lexical_support` is a *proxy* for
faithfulness (share of answer sentences whose content words appear in the cited
evidence); a model-based judge can replace it behind `FaithfulnessJudge`.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
STOPWORDS = frozenset(
    "a an and are as at be been but by can do does for from has have how i if in is it its "
    "of on or should so than that the their them then there these they this to was we were "
    "what when where which who why will with within you your our must may any all not no".split()
)


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _content_tokens(text: str) -> list[str]:
    return [t for t in _tokens(text) if t not in STOPWORDS]


# ---------------------------------------------------------------- retrieval

def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be > 0")


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    _check_k(k)
    if not relevant:
        return 0.0
    return len(relevant & set(retrieved[:k])) / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    _check_k(k)
    return len(relevant & set(retrieved[:k])) / k


def hit_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    _check_k(k)
    return 1.0 if relevant & set(retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    for rank, rid in enumerate(retrieved, start=1):
        if rid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    _check_k(k)
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 1)
              for rank, rid in enumerate(retrieved[:k], start=1) if rid in relevant)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / idcg


def retrieval_scores(retrieved: Sequence[str], relevant: set[str], ks: Sequence[int] = (1, 3, 5)) -> dict:
    out: dict[str, float] = {"mrr": reciprocal_rank(retrieved, relevant)}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(retrieved, relevant, k)
        out[f"precision@{k}"] = precision_at_k(retrieved, relevant, k)
        out[f"hit@{k}"] = hit_at_k(retrieved, relevant, k)
        out[f"ndcg@{k}"] = ndcg_at_k(retrieved, relevant, k)
    return out


# ---------------------------------------------------------------- answers

def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style bag-of-words F1 over content tokens."""
    pred, ref = Counter(_content_tokens(prediction)), Counter(_content_tokens(reference))
    common = sum((pred & ref).values())
    if common == 0:
        return 0.0
    p, r = common / sum(pred.values()), common / sum(ref.values())
    return 2 * p * r / (p + r)


def citation_precision(cited: Sequence[str], relevant: set[str]) -> float:
    """Share of cited chunks that are labelled relevant (0 if nothing cited)."""
    cited_set = set(cited)
    return len(cited_set & relevant) / len(cited_set) if cited_set else 0.0


def citation_recall(cited: Sequence[str], relevant: set[str]) -> float:
    return len(set(cited) & relevant) / len(relevant) if relevant else 0.0


def lexical_support(answer: str, evidence: Sequence[str], threshold: float = 0.6) -> float:
    """Share of answer sentences whose content tokens are >= `threshold` covered by
    the evidence text. 1.0 = every claim has lexical support; a proxy, not proof."""
    vocab = set()
    for text in evidence:
        vocab.update(_content_tokens(text))
    sentences = [s for s in _SENTENCE_RE.split(answer.strip()) if _content_tokens(s)]
    if not sentences:
        return 0.0
    supported = 0
    for s in sentences:
        toks = _content_tokens(s)
        if sum(t in vocab for t in toks) / len(toks) >= threshold:
            supported += 1
    return supported / len(sentences)


class FaithfulnessJudge(Protocol):
    def score(self, question: str, answer: str, evidence: Sequence[str]) -> float:
        """Return a faithfulness score in [0, 1]."""
        ...


class LexicalSupportJudge:
    def __init__(self, threshold: float = 0.6):
        self.threshold = threshold

    def score(self, question: str, answer: str, evidence: Sequence[str]) -> float:
        return lexical_support(answer, evidence, self.threshold)


# ---------------------------------------------------------------- aggregation

def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile (pct in [0, 100])."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def aggregate(per_item: Sequence[dict]) -> dict:
    """Mean of every numeric metric across items, plus latency p50/p95."""
    if not per_item:
        return {"n": 0}
    keys = sorted({k for row in per_item for k, v in row.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "latency_ms"})
    out: dict = {"n": len(per_item)}
    for k in keys:
        vals = [row[k] for row in per_item if k in row]
        out[k] = round(sum(vals) / len(vals), 4)
    lat = [row["latency_ms"] for row in per_item if "latency_ms" in row]
    if lat:
        out["latency_p50_ms"] = round(percentile(lat, 50), 2)
        out["latency_p95_ms"] = round(percentile(lat, 95), 2)
    return out
