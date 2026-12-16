"""Dense vector retriever powered by ONNX / Sentence-Transformers and FAISS IndexFlatIP."""

from __future__ import annotations

import os
from typing import Any

if os.getenv("CODEATLAS_RUNTIME", "onnx") == "torch":
    # Import torch before faiss on macOS arm64 so PyTorch's OpenMP runtime initializes cleanly
    import torch  # noqa: F401

import faiss
import numpy as np

from .cache import LRUCache
from .chunker import CodeChunk
from .sparse_bm25 import RetrievalHit


ONNX_BIENCODER_MAP = {
    "BAAI/bge-small-en-v1.5": "Xenova/bge-small-en-v1.5",
}


class DenseFaissRetriever:
    """Bi-encoder semantic retriever using L2-normalized embeddings + FAISS inner product."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        cache_max_entries: int = 256,
    ) -> None:
        self.model_name = model_name
        self.query_instruction = query_instruction
        self._model: Any = None
        self._index: faiss.IndexFlatIP | None = None
        self._embeddings: np.ndarray | None = None
        self.query_emb_cache: LRUCache[np.ndarray] = LRUCache(max_entries=cache_max_entries)

    def _get_model(self) -> Any:
        if self._model is None:
            runtime = os.getenv("CODEATLAS_RUNTIME", "onnx").lower()
            if runtime == "torch":
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            else:
                from .onnx_models import OnnxBiEncoder

                onnx_repo = ONNX_BIENCODER_MAP.get(self.model_name, self.model_name)
                self._model = OnnxBiEncoder(model_repo=onnx_repo)
        return self._model

    def index(self, chunks: list[CodeChunk], batch_size: int = 1) -> None:
        """Encode all code chunks and populate an exact cosine-similarity FAISS index."""
        self.query_emb_cache.clear()
        if not chunks:
            self._index = None
            self._embeddings = None
            return

        model = self._get_model()
        texts = [c.searchable_text for c in chunks]
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        self._embeddings = vectors
        self._index = index

    def encode_query(self, query: str, use_cache: bool = True) -> np.ndarray:
        """Encode a query with optional LRU caching for repeated searches."""
        normalized_q = query.strip()
        if use_cache:
            cached = self.query_emb_cache.get(normalized_q)
            if cached is not None:
                return cached

        model = self._get_model()
        prompt = f"{self.query_instruction}{normalized_q}" if self.query_instruction else normalized_q
        vec = model.encode(
            [prompt],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        if use_cache:
            self.query_emb_cache.put(normalized_q, vec)
        return vec

    def search(self, query: str, top_k: int = 20, use_cache: bool = True) -> list[RetrievalHit]:
        """Search FAISS IndexFlatIP and return top-k hits ordered by cosine similarity."""
        if self._index is None or not query.strip():
            return []

        q_vec = self.encode_query(query, use_cache=use_cache)
        limit = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(q_vec, limit)

        hits: list[RetrievalHit] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if int(idx) < 0:
                continue
            hits.append(RetrievalHit(chunk_index=int(idx), score=float(score), rank=rank))
        return hits

    @property
    def vector_count(self) -> int:
        return int(self._index.ntotal) if self._index is not None else 0

    @property
    def embedding_dim(self) -> int:
        return int(self._index.d) if self._index is not None else 0
