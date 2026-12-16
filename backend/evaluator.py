"""Offline IR Benchmark Evaluator: MRR@k, Recall@k, NDCG@k, MAP, and p50/p95 latency."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np

from .engine import HybridSearchEngine, RetrievalMode, VALID_MODES


@dataclass(slots=True)
class EvalQuery:
    """Single evaluation query with graded relevance judgments (target -> grade)."""

    query_id: str
    query: str
    category: str  # "lexical", "semantic", or "disambiguation"
    # Relevance targets matched as "{file_path}::{symbol_name}" or substring of symbol/file
    relevances: dict[str, int]


@dataclass(slots=True)
class ModeMetrics:
    """Aggregated IR accuracy and latency metrics for one retrieval mode."""

    mode: str
    num_queries: int
    mrr_at_10: float
    recall_at_5: float
    recall_at_10: float
    ndcg_at_10: float
    map_at_10: float
    p50_latency_ms: float
    p95_latency_ms: float
    by_category: dict[str, dict[str, float]]


def _chunk_key(file_path: str, symbol_name: str) -> str:
    return f"{file_path}::{symbol_name}"


def _dcg_at_k(rels: list[int], k: int) -> float:
    total = 0.0
    for i, rel in enumerate(rels[:k], start=1):
        if rel > 0:
            total += (2**rel - 1) / math.log2(i + 1)
    return total


def _ndcg_at_k(ranked_rels: list[int], ideal_rels: list[int], k: int) -> float:
    idcg = _dcg_at_k(sorted(ideal_rels, reverse=True), k)
    if idcg <= 0.0:
        return 0.0
    return _dcg_at_k(ranked_rels, k) / idcg


def _average_precision_at_k(ranked_rels: list[int], total_relevant: int, k: int) -> float:
    if total_relevant <= 0:
        return 0.0
    hits = 0
    prec_sum = 0.0
    for i, rel in enumerate(ranked_rels[:k], start=1):
        if rel > 0:
            hits += 1
            prec_sum += hits / i
    return prec_sum / min(total_relevant, k)


def evaluate_engine(
    engine: HybridSearchEngine,
    eval_queries: list[EvalQuery],
    modes: tuple[RetrievalMode, ...] = VALID_MODES,
) -> dict:
    """
    Evaluate retrieval modes with cache disabled for true cold query latency.

    Returns per-mode aggregate metrics, category breakdowns, and per-query trace.
    """
    engine.warm_models()

    mode_summaries: list[dict] = []
    per_query_comparison: list[dict] = []

    # Pre-index per-query comparison dict
    query_map: dict[str, dict] = {
        eq.query_id: {
            "query_id": eq.query_id,
            "query": eq.query,
            "category": eq.category,
            "expected": list(eq.relevances.keys()),
            "modes": {},
        }
        for eq in eval_queries
    }

    for mode in modes:
        mrr_scores: list[float] = []
        r5_scores: list[float] = []
        r10_scores: list[float] = []
        ndcg10_scores: list[float] = []
        map10_scores: list[float] = []
        latencies: list[float] = []
        cat_buckets: dict[str, dict[str, list[float]]] = {}

        for eq in eval_queries:
            resp = engine.search(eq.query, mode=mode, top_k=10, use_cache=False)
            latencies.append(resp.timings_ms["total_ms"])

            ranked_keys = [_chunk_key(r.file_path, r.symbol_name) for r in resp.results]
            ranked_rels = [eq.relevances.get(k, 0) for k in ranked_keys]
            ideal_rels = list(eq.relevances.values())
            num_rel = sum(1 for v in ideal_rels if v > 0)

            # MRR@10
            rr = 0.0
            first_hit_rank = None
            for idx, rel in enumerate(ranked_rels[:10], start=1):
                if rel > 0:
                    rr = 1.0 / idx
                    first_hit_rank = idx
                    break

            # Recall@5 and Recall@10
            rel_hits_5 = sum(1 for rel in ranked_rels[:5] if rel > 0)
            rel_hits_10 = sum(1 for rel in ranked_rels[:10] if rel > 0)
            r5 = rel_hits_5 / num_rel if num_rel > 0 else 0.0
            r10 = rel_hits_10 / num_rel if num_rel > 0 else 0.0

            ndcg10 = _ndcg_at_k(ranked_rels, ideal_rels, 10)
            ap10 = _average_precision_at_k(ranked_rels, num_rel, 10)

            mrr_scores.append(rr)
            r5_scores.append(r5)
            r10_scores.append(r10)
            ndcg10_scores.append(ndcg10)
            map10_scores.append(ap10)

            bucket = cat_buckets.setdefault(
                eq.category, {"mrr": [], "r10": [], "ndcg10": []}
            )
            bucket["mrr"].append(rr)
            bucket["r10"].append(r10)
            bucket["ndcg10"].append(ndcg10)

            top1 = resp.results[0] if resp.results else None
            query_map[eq.query_id]["modes"][mode] = {
                "first_hit_rank": first_hit_rank,
                "rr": round(rr, 4),
                "ndcg10": round(ndcg10, 4),
                "latency_ms": resp.timings_ms["total_ms"],
                "top1_key": _chunk_key(top1.file_path, top1.symbol_name) if top1 else None,
            }

        by_cat = {
            cat: {
                "count": len(vals["mrr"]),
                "mrr_at_10": round(float(np.mean(vals["mrr"])), 4),
                "recall_at_10": round(float(np.mean(vals["r10"])), 4),
                "ndcg_at_10": round(float(np.mean(vals["ndcg10"])), 4),
            }
            for cat, vals in cat_buckets.items()
        }

        summary = ModeMetrics(
            mode=mode,
            num_queries=len(eval_queries),
            mrr_at_10=round(float(np.mean(mrr_scores)), 4) if mrr_scores else 0.0,
            recall_at_5=round(float(np.mean(r5_scores)), 4) if r5_scores else 0.0,
            recall_at_10=round(float(np.mean(r10_scores)), 4) if r10_scores else 0.0,
            ndcg_at_10=round(float(np.mean(ndcg10_scores)), 4) if ndcg10_scores else 0.0,
            map_at_10=round(float(np.mean(map10_scores)), 4) if map10_scores else 0.0,
            p50_latency_ms=round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
            p95_latency_ms=round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
            by_category=by_cat,
        )
        mode_summaries.append(asdict(summary))

    per_query_comparison = list(query_map.values())
    return {
        "total_queries": len(eval_queries),
        "total_chunks": len(engine.chunks),
        "modes": mode_summaries,
        "queries": per_query_comparison,
    }
