import math

import pytest

from app.evaluation import metrics as M

RET = ["a", "x", "b", "y", "z"]
REL = {"a", "b", "c"}


def test_recall_precision_hit():
    assert M.recall_at_k(RET, REL, 1) == pytest.approx(1 / 3)
    assert M.recall_at_k(RET, REL, 5) == pytest.approx(2 / 3)
    assert M.precision_at_k(RET, REL, 5) == pytest.approx(2 / 5)
    assert M.hit_at_k(["x", "y"], REL, 2) == 0.0
    assert M.hit_at_k(RET, REL, 1) == 1.0


def test_reciprocal_rank():
    assert M.reciprocal_rank(["x", "y", "b"], REL) == pytest.approx(1 / 3)
    assert M.reciprocal_rank(["x"], REL) == 0.0


def test_ndcg_hand_computed():
    # relevant at ranks 1 and 3; 3 relevant overall so IDCG@5 covers ranks 1..3
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert M.ndcg_at_k(RET, REL, 5) == pytest.approx(dcg / idcg)
    assert M.ndcg_at_k(["a", "b", "c"], REL, 3) == pytest.approx(1.0)


def test_empty_relevance_and_bad_k():
    assert M.recall_at_k(RET, set(), 3) == 0.0
    assert M.ndcg_at_k(RET, set(), 3) == 0.0
    with pytest.raises(ValueError):
        M.recall_at_k(RET, REL, 0)


def test_token_f1_ignores_stopwords_and_case():
    assert M.token_f1("Within 60 days of purchase.", "within 60 days") == pytest.approx(0.8)
    assert M.token_f1("nothing alike", "completely different") == 0.0


def test_citation_precision_recall():
    assert M.citation_precision(["a", "x"], REL) == 0.5
    assert M.citation_precision([], REL) == 0.0
    assert M.citation_recall(["a", "b"], REL) == pytest.approx(2 / 3)


def test_lexical_support_flags_unsupported_sentence():
    evidence = ["Escalate a SEV1 to the incident commander within 15 minutes."]
    supported = "Escalate a SEV1 to the incident commander within 15 minutes."
    assert M.lexical_support(supported, evidence) == 1.0
    mixed = supported + " Free pizza is served to every responder afterwards."
    assert M.lexical_support(mixed, evidence) == 0.5
    assert M.lexical_support("", evidence) == 0.0


def test_percentile_and_aggregate():
    assert M.percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert M.percentile([], 95) == 0.0
    agg = M.aggregate([{"mrr": 1.0, "latency_ms": 10, "flag": True},
                       {"mrr": 0.5, "latency_ms": 30, "flag": False}])
    assert agg["n"] == 2 and agg["mrr"] == 0.75
    assert agg["latency_p50_ms"] == 20 and "flag" not in agg


def test_aggregate_reports_count_for_partial_metrics():
    agg = M.aggregate([{"mrr": 1.0, "answer_f1": 0.9}, {"mrr": 0.5}, {"mrr": 0.0}])
    assert agg["n"] == 3 and agg["answer_f1"] == 0.9 and agg["answer_f1_n"] == 1
    assert "mrr_n" not in agg
