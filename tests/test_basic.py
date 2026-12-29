"""Offline tests: a fake model and word-count embeddings, so no key or download is needed."""
import json
import re
import zlib
from pathlib import Path

from chromadb import EmbeddingFunction
from llama_index.core.embeddings import BaseEmbedding

from offerlab.assistant import answer, recommend
from offerlab.evaluate import answer_scores, has_fact, retrieval_scores
from offerlab.privacy import redact
from offerlab.retrieval import ChromaRetriever, LlamaIndexRetriever

TESTSET = json.loads((Path(__file__).parent.parent / "data" / "testset.json").read_text())

def vec(text):
    v = [0.0] * 256
    for w in re.findall(r"[a-z]+", text.lower()):
        v[zlib.crc32(w.encode()) % 256] += 1.0
    return v

class WordEF(EmbeddingFunction):
    def __init__(self): pass
    def __call__(self, input): return [vec(t) for t in input]
    @staticmethod
    def name(): return "word-count"
    def get_config(self): return {}
    @staticmethod
    def build_from_config(config): return WordEF()

class WordEmbed(BaseEmbedding):
    def _get_text_embedding(self, text): return vec(text)
    def _get_query_embedding(self, query): return vec(query)
    async def _aget_query_embedding(self, query): return vec(query)

def fake(reply):
    return lambda system, user: {"text": reply, "seconds": 0.0, "cost": 0.0}

def test_redact():
    out = redact("mail a.b@x.com, call +91 98765 43210, card 4111 1111 1111 1111, spend Rs 1,500")
    assert out == "mail [EMAIL], call [PHONE], card [CARD], spend Rs 1,500"

def test_facts_match_whole_numbers():
    assert has_fact("You earn 5 points.", "5")
    assert not has_fact("Capped at Rs 500.", "5")
    assert not has_fact("Spend Rs 1,500.", "500")

def test_both_backends_retrieve():
    for r in (ChromaRetriever(WordEF()), LlamaIndexRetriever(WordEmbed())):
        assert len(r.search("fuel surcharge petrol", 3)) == 3
        assert 0 <= retrieval_scores(TESTSET, r)["mrr"] <= 1

def test_consent_and_invented_offer_blocked():
    r = ChromaRetriever(WordEF())
    assert recommend({"interests": ["gym"], "marketing_consent": False}, r, fake("OFF07: x"))["offer"] is None
    assert recommend({"interests": ["gym"], "marketing_consent": True}, r, fake("OFF99: x"))["offer"] is None

def test_refusal_scoring():
    summary, rows = answer_scores(TESTSET, ChromaRetriever(WordEF()), fake("NOT_FOUND"))
    assert summary["refusal_accuracy"] == 1 and summary["answer_accuracy"] == 0
    assert len(rows) == len(TESTSET) == 30
