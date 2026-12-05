import pytest

from app.rag.reranking.lexical import LexicalReranker
from app.rag.types import RetrievedChunk

# Real chunks and question q28 from benchmarks/halcyon-handbook, where the old
# Jaccard reranker promoted the short pagination chunk over the right answer.
LONG_ANSWER = RetrievedChunk("dep-02", 'All services deploy through the Beacon pipeline. A change must pass unit tests, the integration suite, and a canary stage that serves 5% of traffic for 20 minutes before full rollout. The canary is rolled back automatically if the error rate exceeds 1% or p99 latency rises by more than 25%.', 0.030, {})
SHORT_DISTRACTOR = RetrievedChunk("api-03", 'List endpoints use cursor pagination. Pass the `next_cursor` value from a response as the `cursor` query parameter to fetch the next page. The maximum page size is 200 items and the default is 50.', 0.029, {})


def test_long_relevant_chunk_beats_short_distractor():
    """Regression for ADR-0004: Jaccard divided by chunk length and promoted short chunks."""
    out = LexicalReranker().rerank("What makes the automated release check undo a new version?",
                                   [LONG_ANSWER, SHORT_DISTRACTOR], top_n=2)
    assert out[0].id == "dep-02"


def test_retrieval_prior_breaks_ties_in_coverage():
    a = RetrievedChunk("a", "refund policy details", 0.9, {})
    b = RetrievedChunk("b", "refund policy summary", 0.1, {})
    out = LexicalReranker().rerank("refund policy", [b, a], top_n=2)
    assert [c.id for c in out] == ["a", "b"]


def test_weight_extremes():
    strong = RetrievedChunk("strong", "unrelated text", 1.0, {})
    match = RetrievedChunk("match", "escalation path for incidents", 0.0, {})
    q = "incident escalation path"
    assert LexicalReranker(weight=0.0).rerank(q, [strong, match], 2)[0].id == "strong"
    assert LexicalReranker(weight=1.0).rerank(q, [strong, match], 2)[0].id == "match"
    with pytest.raises(ValueError):
        LexicalReranker(weight=1.5)


def test_metadata_records_components_and_preserves_original():
    out = LexicalReranker().rerank("canary rollback", [LONG_ANSWER], top_n=1)
    assert out[0].metadata["retrieval_score"] == 0.030
    assert 0 < out[0].metadata["query_coverage"] <= 1
    assert LONG_ANSWER.metadata == {}            # input not mutated


def test_empty_and_stopword_only_queries():
    assert LexicalReranker().rerank("anything", [], top_n=3) == []
    out = LexicalReranker().rerank("what is the", [SHORT_DISTRACTOR, LONG_ANSWER], top_n=2)
    # no content words -> pure retrieval order (dep-02 has the higher retrieval score)
    assert [c.id for c in out] == ["dep-02", "api-03"]


class _FakeCrossEncoder:
    """Scores by a fixed lookup so ordering logic is tested without a model download."""
    def __init__(self, table):
        self.table, self.calls = table, []

    def predict(self, pairs, batch_size=32):
        self.calls.append(pairs)
        return [self.table[text] for _, text in pairs]


def test_cross_encoder_orders_by_model_score():
    from app.integrations.crossencoder.reranker import CrossEncoderReranker

    fake = _FakeCrossEncoder({LONG_ANSWER.text: 7.5, SHORT_DISTRACTOR.text: -3.0})
    out = CrossEncoderReranker(model=fake).rerank("q", [SHORT_DISTRACTOR, LONG_ANSWER], top_n=1)
    assert [c.id for c in out] == ["dep-02"]
    assert out[0].metadata["cross_encoder_score"] == 7.5
    assert fake.calls[0][0] == ("q", SHORT_DISTRACTOR.text)


def test_cross_encoder_prior_weight_and_validation():
    from app.integrations.crossencoder.reranker import CrossEncoderReranker

    fake = _FakeCrossEncoder({LONG_ANSWER.text: 0.0, SHORT_DISTRACTOR.text: 1.0})
    # prior_weight=1 ignores the model and keeps retrieval order (dep-02 scored higher)
    out = CrossEncoderReranker(model=fake, prior_weight=1.0).rerank("q", [LONG_ANSWER, SHORT_DISTRACTOR], 2)
    assert out[0].id == "dep-02"
    assert CrossEncoderReranker(model=fake).rerank("q", [], 3) == []
    with pytest.raises(ValueError):
        CrossEncoderReranker(model=fake, prior_weight=-0.1)
