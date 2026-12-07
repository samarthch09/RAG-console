"""An offline answerer: quotes the best-matching sentence from the top chunks.

No model, no network, deterministic. It is the lower bound in the benchmark
reports and the GENERATOR=extractive option for running the platform without
an LLM key. It does not paraphrase or reason; it only quotes."""
from __future__ import annotations

from app.rag.text import SENTENCE_RE, content_tokens
from app.rag.types import RetrievedChunk


class ExtractiveAnswerer:
    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences

    def _pick(self, question: str, contexts: list[RetrievedChunk]) -> list[tuple[int, str, str]]:
        q = set(content_tokens(question))
        picked = []
        for n, ctx in enumerate(contexts[: self.max_sentences], 1):
            best, best_score = None, 0.0
            for sent in SENTENCE_RE.split(ctx.text):
                toks = set(content_tokens(sent))
                score = len(q & toks) / (len(toks) or 1)
                if score > best_score:
                    best, best_score = sent.strip(), score
            if best:
                picked.append((n, ctx.id, best))
        return picked

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> dict:
        picked = self._pick(question, contexts)
        return {
            "answer": " ".join(s for _, _, s in picked),
            "citations": [{"chunk_id": cid, "snippet": s[:80]} for _, cid, s in picked],
            "usage": {"model": "extractive-baseline"},
        }

    def generate_stream(self, question: str, contexts: list[RetrievedChunk]):
        """Same answer, word by word, with a [n] marker after each quoted sentence."""
        for n, _cid, sentence in self._pick(question, contexts):
            for word in sentence.split():
                yield word + " "
            yield f"[{n}] "
