"""Code-aware BM25 lexical retriever with symbol/signature boosting."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from rank_bm25 import BM25Okapi

from .chunker import CodeChunk, tokenize_code


@dataclass(slots=True)
class RetrievalHit:
    """Single scored hit from a retriever stage."""

    chunk_index: int
    score: float
    rank: int


class SparseBM25Retriever:
    """BM25Okapi retriever over code chunks using identifier-splitting tokenization."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._bm25: BM25Okapi | None = None
        self._corpus_tokens: list[list[str]] = []

    def index(self, chunks: list[CodeChunk]) -> None:
        """Build BM25 inverted index with 2x weight on symbol signatures and docstrings."""
        tokenized_docs: list[list[str]] = []
        for chunk in chunks:
            symbol_tokens = tokenize_code(f"{chunk.symbol_name} {chunk.signature}")
            doc_tokens = tokenize_code(chunk.docstring)
            body_tokens = tokenize_code(chunk.content)
            # Repeat symbol/signature tokens twice to boost identifier precision
            combined = symbol_tokens + symbol_tokens + doc_tokens + body_tokens
            if not combined:
                combined = ["empty"]
            tokenized_docs.append(combined)

        self._corpus_tokens = tokenized_docs
        if tokenized_docs:
            self._bm25 = BM25Okapi(tokenized_docs, k1=self.k1, b=self.b)
            # Clamp negative Robertson-Sparck Jones IDFs so small uploaded repos (<=2 chunks) still match
            for word, idf_val in list(self._bm25.idf.items()):
                if idf_val <= 0.0:
                    self._bm25.idf[word] = 0.25
        else:
            self._bm25 = None

    def search(self, query: str, top_k: int = 20) -> list[RetrievalHit]:
        """Return top-k chunks ranked by BM25 score."""
        if not self._bm25 or not query.strip():
            return []

        q_tokens = tokenize_code(query)
        if not q_tokens:
            return []

        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        if scores.size == 0:
            return []

        limit = min(top_k, scores.size)
        top_indices = np.argpartition(scores, -limit)[-limit:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        hits: list[RetrievalHit] = []
        for rank, idx in enumerate(top_indices, start=1):
            score = float(scores[idx])
            if score <= 0.0:
                continue
            hits.append(RetrievalHit(chunk_index=int(idx), score=score, rank=rank))
        return hits
