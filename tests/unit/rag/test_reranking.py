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


def test_cross_encoder_rejects_non_finite_scores():
    """NaN scores once made the reranker a silent no-op; they must fail loudly."""
    from app.integrations.crossencoder.reranker import CrossEncoderReranker

    fake = _FakeCrossEncoder({LONG_ANSWER.text: float("nan"), SHORT_DISTRACTOR.text: 1.0})
    with pytest.raises(ValueError, match="non-finite"):
        CrossEncoderReranker(model=fake).rerank("q", [LONG_ANSWER, SHORT_DISTRACTOR], 2)


def test_realign_parameters_copies_misaligned_tensors():
    torch = pytest.importorskip("torch")
    from app.integrations.crossencoder.reranker import realign_parameters

    raw = torch.zeros(1 + 8 * 8, dtype=torch.uint8)
    misaligned = raw[1:].view(torch.uint8)               # starts 1 byte into the buffer
    layer = torch.nn.Module()
    layer.register_buffer("w", misaligned)
    assert layer.w.data_ptr() % 64 != 0
    assert realign_parameters(layer) == 1
    assert layer.w.data_ptr() % 64 == 0
    assert realign_parameters(layer) == 0                # idempotent


def test_factory_builds_each_reranker():
    from app.rag.reranking.factory import build_reranker

    assert build_reranker("none") is None
    assert isinstance(build_reranker("lexical", weight=0.5), LexicalReranker)
    with pytest.raises(ValueError):
        build_reranker("magic")


@pytest.mark.skipif(not __import__("os").environ.get("INDEX_RUN_MODEL_TESTS"),
                    reason="downloads a model; set INDEX_RUN_MODEL_TESTS=1")
def test_real_cross_encoder_ranks_paraphrase_answer_first():
    """Runs the real model. Guards against it silently returning NaN (see realign_parameters)."""
    pytest.importorskip("sentence_transformers")
    from app.integrations.crossencoder.reranker import CrossEncoderReranker

    q = "How many weeks off do I get when I have a baby and I'm the main carer?"
    cands = [RetrievedChunk("api-03", SHORT_DISTRACTOR.text, 0.9, {}),
             RetrievedChunk("hr-02", "Primary caregivers receive 20 weeks of fully paid parental leave.", 0.1, {})]
    out = CrossEncoderReranker().rerank(q, cands, top_n=2)
    assert out[0].id == "hr-02"


def test_reranker_setting_rejects_unknown_values():
    from pydantic import ValidationError
    from app.core.config import Settings

    assert Settings(reranker="cross-encoder").reranker == "cross-encoder"
    with pytest.raises(ValidationError):
        Settings(reranker="cross_encoder")


def test_bm25_and_hybrid_honour_filters():
    from app.rag.retrieval.base import HybridRetriever
    from app.rag.retrieval.bm25 import BM25

    docs = [RetrievedChunk("mine", "refund policy", 0, {"workspace_id": "a"}),
            RetrievedChunk("theirs", "refund policy refund", 0, {"workspace_id": "b"})]
    assert [c.id for c in BM25(docs).search("refund", 5, {"workspace_id": "a"})] == ["mine"]
    hybrid = HybridRetriever(dense=None, sparse=BM25(docs))
    assert [c.id for c in hybrid.search("refund", filters={"workspace_id": "a"}, mode="sparse")] == ["mine"]
