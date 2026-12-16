"""Unit tests for HybridSearchEngine, RRF fusion, LRU cache, and evaluator math."""

from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.chunker import CodeChunk
from backend.config import EngineConfig
from backend.engine import HybridSearchEngine
from backend.evaluator import EvalQuery, evaluate_engine


class _StubModel:
    """Deterministic bag-of-hash embeddings for fast offline unit testing."""

    def encode(self, texts, normalize_embeddings=True, **_kwargs):
        vecs = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for word in t.lower().split():
                idx = sum(ord(ch) for ch in word) % 64
                vecs[i, idx] += 1.0
            norm = np.linalg.norm(vecs[i])
            if normalize_embeddings and norm > 0:
                vecs[i] /= norm
        return vecs


class _StubCrossEncoder:
    def predict(self, pairs, **_kwargs):
        scores = []
        for q, doc in pairs:
            q_words = set(q.lower().split())
            d_words = set(doc.lower().split())
            overlap = len(q_words & d_words)
            scores.append(float(overlap) - 0.5)
        return np.asarray(scores, dtype=np.float32)


def _sample_chunks() -> list[CodeChunk]:
    return [
        CodeChunk(
            chunk_id="c1",
            file_path="auth/webhooks.py",
            language="python",
            symbol_name="verify_webhook_signature",
            symbol_type="function",
            start_line=1,
            end_line=10,
            signature="def verify_webhook_signature():",
            docstring="Verify HMAC-SHA256 webhook signature.",
            content="def verify_webhook_signature():\n    return hmac.compare_digest(a, b)",
        ),
        CodeChunk(
            chunk_id="c2",
            file_path="cache/lru.py",
            language="python",
            symbol_name="LRUCache",
            symbol_type="class",
            start_line=1,
            end_line=15,
            signature="class LRUCache:",
            docstring="O(1) eviction cache.",
            content="class LRUCache:\n    pass",
        ),
        CodeChunk(
            chunk_id="c3",
            file_path="ui/hook.ts",
            language="typescript",
            symbol_name="useDebounce",
            symbol_type="function",
            start_line=1,
            end_line=8,
            signature="export function useDebounce()",
            docstring="",
            content="export function useDebounce() { return null; }",
        ),
    ]


def _make_stubbed_engine() -> HybridSearchEngine:
    engine = HybridSearchEngine(EngineConfig())
    engine.dense._model = _StubModel()
    engine.reranker._model = _StubCrossEncoder()
    engine.index_chunks(_sample_chunks(), source_label="unit_test")
    return engine


def test_all_modes_and_lru_cache_hit():
    engine = _make_stubbed_engine()

    for mode in ("bm25", "dense", "hybrid_rrf", "hybrid_rerank"):
        res = engine.search("verify webhook signature", mode=mode, top_k=2)
        assert res.cache_hit is False
        assert len(res.results) >= 1
        assert res.results[0].symbol_name == "verify_webhook_signature"

    # Second call with same args should hit LRU response cache
    cached = engine.search("verify webhook signature", mode="hybrid_rerank", top_k=2)
    assert cached.cache_hit is True
    assert engine.stats()["response_cache"]["hits"] >= 1


def test_language_filter_restricts_results():
    engine = _make_stubbed_engine()
    res = engine.search("debounce hook", mode="bm25", top_k=5, language_filter="typescript")
    assert all(r.language == "typescript" for r in res.results)


def test_evaluator_computes_valid_ir_metrics():
    engine = _make_stubbed_engine()
    queries = [
        EvalQuery(
            query_id="q1",
            query="verify webhook signature",
            category="lexical",
            relevances={"auth/webhooks.py::verify_webhook_signature": 2},
        )
    ]
    report = evaluate_engine(engine, queries)
    assert report["total_queries"] == 1
    assert len(report["modes"]) == 4
    for row in report["modes"]:
        assert 0.0 <= row["mrr_at_10"] <= 1.0
        assert 0.0 <= row["ndcg_at_10"] <= 1.0
