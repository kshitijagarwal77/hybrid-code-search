"""Information retrieval and classification evaluation helpers."""

from __future__ import annotations

import math
import numpy as np


def compute_cosine_similarity_matrix(queries: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """L2-normalize embeddings and compute pairwise cosine similarity via dot product."""
    q_norm = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    d_norm = docs / np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
    return q_norm @ d_norm.T


def compute_ndcg_at_k(relevances: list[int], ideal_relevances: list[int], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain evaluating graded ranking quality at cutoff k."""
    def _dcg(vals: list[int]) -> float:
        return sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(vals[:k], start=1) if rel > 0)

    idcg = _dcg(sorted(ideal_relevances, reverse=True))
    return (_dcg(relevances) / idcg) if idcg > 0 else 0.0


def compute_reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse heterogeneous ranked lists without score calibration via 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def compute_pr_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Area under precision-recall curve for imbalanced binary classification."""
    order = np.argsort(-y_scores)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(np.sum(y_true)), 1)
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))
