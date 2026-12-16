"""Cross-Encoder neural reranker for second-stage precision scoring."""

from __future__ import annotations

import math
import os
from typing import Any

from .chunker import CodeChunk


ONNX_RERANKER_MAP = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "Xenova/ms-marco-MiniLM-L-6-v2",
}


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class NeuralReranker:
    """Reranks top fused candidates jointly conditioned on (query, code_chunk)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            runtime = os.getenv("CODEATLAS_RUNTIME", "onnx").lower()
            if runtime == "torch":
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
            else:
                from .onnx_models import OnnxCrossEncoder

                onnx_repo = ONNX_RERANKER_MAP.get(self.model_name, self.model_name)
                self._model = OnnxCrossEncoder(model_repo=onnx_repo)
        return self._model

    def rerank(
        self,
        query: str,
        candidate_indices: list[int],
        chunks: list[CodeChunk],
    ) -> list[tuple[int, float, float]]:
        """
        Score each candidate with the Cross-Encoder.

        Returns list of (chunk_index, calibrated_prob, raw_logit) sorted descending.
        """
        if not candidate_indices or not query.strip():
            return []

        model = self._get_model()
        pairs = [(query, chunks[idx].searchable_text[:1800]) for idx in candidate_indices]
        raw_scores = model.predict(pairs, show_progress_bar=False)

        scored: list[tuple[int, float, float]] = []
        for idx, raw in zip(candidate_indices, raw_scores):
            logit = float(raw)
            scored.append((idx, round(_sigmoid(logit), 6), round(logit, 6)))

        scored.sort(key=lambda item: item[2], reverse=True)
        return scored
