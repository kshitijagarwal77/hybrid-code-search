"""Unified Hybrid Search Engine: BM25 + FAISS Dense + RRF Fusion + Cross-Encoder Reranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Literal

from .cache import LRUCache
from .chunker import CodeChunk, chunk_directory
from .config import EngineConfig
from .dense_faiss import DenseFaissRetriever
from .reranker import NeuralReranker
from .sparse_bm25 import RetrievalHit, SparseBM25Retriever


RetrievalMode = Literal["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]
VALID_MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid_rrf", "hybrid_rerank")


@dataclass(slots=True)
class SearchResultItem:
    """Single ranked search result with full stage-by-stage attribution."""

    rank: int
    chunk_id: str
    file_path: str
    language: str
    symbol_name: str
    symbol_type: str
    start_line: int
    end_line: int
    signature: str
    docstring: str
    content: str
    final_score: float
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    rerank_prob: float | None = None
    rerank_logit: float | None = None
    matched_by: list[str] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class SearchResponse:
    """Structured search response including per-stage latency telemetry."""

    query: str
    mode: RetrievalMode
    top_k: int
    language_filter: str | None
    total_chunks_indexed: int
    cache_hit: bool
    timings_ms: dict[str, float]
    results: list[SearchResultItem]

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "mode": self.mode,
            "top_k": self.top_k,
            "language_filter": self.language_filter,
            "total_chunks_indexed": self.total_chunks_indexed,
            "cache_hit": self.cache_hit,
            "timings_ms": self.timings_ms,
            "results": [r.to_dict() for r in self.results],
        }


class HybridSearchEngine:
    """Orchestrates AST chunking, sparse BM25, dense FAISS, RRF fusion, and reranking."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.chunks: list[CodeChunk] = []
        self.source_label: str = "uninitialized"
        self.last_index_time_ms: float = 0.0

        self.bm25 = SparseBM25Retriever(k1=self.config.bm25_k1, b=self.config.bm25_b)
        self.dense = DenseFaissRetriever(
            model_name=self.config.embedding_model,
            query_instruction=self.config.query_instruction,
            cache_max_entries=self.config.cache_max_entries,
        )
        self.reranker = NeuralReranker(model_name=self.config.reranker_model)
        self.response_cache: LRUCache[SearchResponse] = LRUCache(
            max_entries=self.config.cache_max_entries
        )

    def index_chunks(self, chunks: list[CodeChunk], source_label: str = "custom") -> dict:
        """Index a list of CodeChunk objects across BM25 and FAISS."""
        t0 = time.perf_counter()
        self.chunks = list(chunks)
        self.source_label = source_label
        self.response_cache.clear()

        self.bm25.index(self.chunks)
        self.dense.index(self.chunks)

        self.last_index_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self.stats()

    def index_directory(self, directory: Path, source_label: str | None = None) -> dict:
        """Chunk and index all supported source files inside a directory."""
        chunks = chunk_directory(
            directory,
            max_lines=self.config.max_chunk_lines,
            overlap=self.config.chunk_overlap_lines,
        )
        label = source_label or str(directory)
        return self.index_chunks(chunks, source_label=label)

    def warm_models(self) -> None:
        """Preload embedding and cross-encoder models to eliminate cold-start latency."""
        self.dense._get_model()
        self.reranker._get_model()

    def _matches_language(self, chunk_idx: int, language_filter: str | None) -> bool:
        if not language_filter or language_filter.lower() == "all":
            return True
        return self.chunks[chunk_idx].language.lower() == language_filter.lower()

    def _reciprocal_rank_fusion(
        self,
        bm25_hits: list[RetrievalHit],
        dense_hits: list[RetrievalHit],
    ) -> list[tuple[int, float, dict[int, RetrievalHit], dict[int, RetrievalHit]]]:
        """Fuse sparse and dense ranked lists using Reciprocal Rank Fusion."""
        k = self.config.rrf_k
        bm25_map = {h.chunk_index: h for h in bm25_hits}
        dense_map = {h.chunk_index: h for h in dense_hits}
        all_indices = set(bm25_map.keys()) | set(dense_map.keys())

        fused: list[tuple[int, float]] = []
        for idx in all_indices:
            score = 0.0
            if idx in bm25_map:
                score += self.config.bm25_weight / (k + bm25_map[idx].rank)
            if idx in dense_map:
                score += self.config.dense_weight / (k + dense_map[idx].rank)
            fused.append((idx, score))

        fused.sort(key=lambda item: item[1], reverse=True)
        return [(idx, score, bm25_map, dense_map) for idx, score in fused]

    def search(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
        language_filter: str | None = None,
        use_cache: bool = True,
    ) -> SearchResponse:
        """Run retrieval in the requested mode and return attributed, timed results."""
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Expected one of {VALID_MODES}")

        k_out = max(1, min(top_k or self.config.default_top_k, 50))
        norm_query = query.strip()
        lang_key = (language_filter or "all").lower()
        cache_key = f"{mode}|{k_out}|{lang_key}|{norm_query}"

        t_total_start = time.perf_counter()
        if use_cache and norm_query:
            cached = self.response_cache.get(cache_key)
            if cached is not None:
                cache_ms = round((time.perf_counter() - t_total_start) * 1000.0, 3)
                return SearchResponse(
                    query=cached.query,
                    mode=cached.mode,
                    top_k=cached.top_k,
                    language_filter=cached.language_filter,
                    total_chunks_indexed=cached.total_chunks_indexed,
                    cache_hit=True,
                    timings_ms={**cached.timings_ms, "total_ms": cache_ms},
                    results=cached.results,
                )

        if not norm_query or not self.chunks:
            return SearchResponse(
                query=norm_query,
                mode=mode,
                top_k=k_out,
                language_filter=None if lang_key == "all" else lang_key,
                total_chunks_indexed=len(self.chunks),
                cache_hit=False,
                timings_ms={"bm25_ms": 0.0, "dense_ms": 0.0, "rrf_ms": 0.0, "rerank_ms": 0.0, "total_ms": 0.0},
                results=[],
            )

        pool_k = max(self.config.candidate_pool_k, k_out * 3)
        # Oversample slightly when language filter is active
        fetch_k = pool_k * 2 if lang_key != "all" else pool_k

        bm25_ms = 0.0
        dense_ms = 0.0
        rrf_ms = 0.0
        rerank_ms = 0.0

        bm25_hits: list[RetrievalHit] = []
        dense_hits: list[RetrievalHit] = []

        if mode in {"bm25", "hybrid_rrf", "hybrid_rerank"}:
            t0 = time.perf_counter()
            raw_bm25 = self.bm25.search(norm_query, top_k=fetch_k)
            bm25_hits = [h for h in raw_bm25 if self._matches_language(h.chunk_index, lang_key)]
            # Re-number filtered ranks cleanly
            for r, h in enumerate(bm25_hits, start=1):
                h.rank = r
            bm25_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if mode in {"dense", "hybrid_rrf", "hybrid_rerank"}:
            t0 = time.perf_counter()
            raw_dense = self.dense.search(norm_query, top_k=fetch_k, use_cache=use_cache)
            dense_hits = [h for h in raw_dense if self._matches_language(h.chunk_index, lang_key)]
            for r, h in enumerate(dense_hits, start=1):
                h.rank = r
            dense_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        results: list[SearchResultItem] = []

        if mode == "bm25":
            for rank, hit in enumerate(bm25_hits[:k_out], start=1):
                c = self.chunks[hit.chunk_index]
                results.append(
                    SearchResultItem(
                        rank=rank,
                        chunk_id=c.chunk_id,
                        file_path=c.file_path,
                        language=c.language,
                        symbol_name=c.symbol_name,
                        symbol_type=c.symbol_type,
                        start_line=c.start_line,
                        end_line=c.end_line,
                        signature=c.signature,
                        docstring=c.docstring,
                        content=c.content,
                        final_score=round(hit.score, 6),
                        bm25_rank=hit.rank,
                        bm25_score=round(hit.score, 6),
                        matched_by=["bm25"],
                    )
                )
        elif mode == "dense":
            for rank, hit in enumerate(dense_hits[:k_out], start=1):
                c = self.chunks[hit.chunk_index]
                results.append(
                    SearchResultItem(
                        rank=rank,
                        chunk_id=c.chunk_id,
                        file_path=c.file_path,
                        language=c.language,
                        symbol_name=c.symbol_name,
                        symbol_type=c.symbol_type,
                        start_line=c.start_line,
                        end_line=c.end_line,
                        signature=c.signature,
                        docstring=c.docstring,
                        content=c.content,
                        final_score=round(hit.score, 6),
                        dense_rank=hit.rank,
                        dense_score=round(hit.score, 6),
                        matched_by=["dense"],
                    )
                )
        else:
            t0 = time.perf_counter()
            fused_rows = self._reciprocal_rank_fusion(bm25_hits, dense_hits)
            rrf_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            bm25_map = fused_rows[0][2] if fused_rows else {}
            dense_map = fused_rows[0][3] if fused_rows else {}
            rrf_score_map = {idx: score for idx, score, _, _ in fused_rows}

            if mode == "hybrid_rrf":
                for rank, (idx, score, _, _) in enumerate(fused_rows[:k_out], start=1):
                    c = self.chunks[idx]
                    b_hit = bm25_map.get(idx)
                    d_hit = dense_map.get(idx)
                    sources = []
                    if b_hit:
                        sources.append("bm25")
                    if d_hit:
                        sources.append("dense")
                    results.append(
                        SearchResultItem(
                            rank=rank,
                            chunk_id=c.chunk_id,
                            file_path=c.file_path,
                            language=c.language,
                            symbol_name=c.symbol_name,
                            symbol_type=c.symbol_type,
                            start_line=c.start_line,
                            end_line=c.end_line,
                            signature=c.signature,
                            docstring=c.docstring,
                            content=c.content,
                            final_score=round(score, 6),
                            bm25_rank=b_hit.rank if b_hit else None,
                            bm25_score=round(b_hit.score, 6) if b_hit else None,
                            dense_rank=d_hit.rank if d_hit else None,
                            dense_score=round(d_hit.score, 6) if d_hit else None,
                            rrf_score=round(score, 6),
                            matched_by=sources,
                        )
                    )
            else:
                # hybrid_rerank: cross-encoder scores top rerank_pool_k fused candidates,
                # then blends calibrated cross-encoder probability with normalized RRF prior.
                rerank_k = max(k_out, self.config.rerank_pool_k)
                candidate_indices = [idx for idx, _, _, _ in fused_rows[:rerank_k]]
                max_rrf = max((rrf_score_map.get(idx, 0.0) for idx in candidate_indices), default=1.0) or 1.0
                t1 = time.perf_counter()
                reranked = self.reranker.rerank(norm_query, candidate_indices, self.chunks)
                rerank_ms = round((time.perf_counter() - t1) * 1000.0, 2)

                blended = [
                    (
                        idx,
                        prob,
                        logit,
                        round(0.55 * prob + 0.45 * (rrf_score_map.get(idx, 0.0) / max_rrf), 6),
                    )
                    for idx, prob, logit in reranked
                ]
                blended.sort(key=lambda row: row[3], reverse=True)

                for rank, (idx, prob, logit, final_score) in enumerate(blended[:k_out], start=1):
                    c = self.chunks[idx]
                    b_hit = bm25_map.get(idx)
                    d_hit = dense_map.get(idx)
                    sources = []
                    if b_hit:
                        sources.append("bm25")
                    if d_hit:
                        sources.append("dense")
                    sources.append("reranker")
                    results.append(
                        SearchResultItem(
                            rank=rank,
                            chunk_id=c.chunk_id,
                            file_path=c.file_path,
                            language=c.language,
                            symbol_name=c.symbol_name,
                            symbol_type=c.symbol_type,
                            start_line=c.start_line,
                            end_line=c.end_line,
                            signature=c.signature,
                            docstring=c.docstring,
                            content=c.content,
                            final_score=final_score,
                            bm25_rank=b_hit.rank if b_hit else None,
                            bm25_score=round(b_hit.score, 6) if b_hit else None,
                            dense_rank=d_hit.rank if d_hit else None,
                            dense_score=round(d_hit.score, 6) if d_hit else None,
                            rrf_score=round(rrf_score_map.get(idx, 0.0), 6),
                            rerank_prob=prob,
                            rerank_logit=logit,
                            matched_by=sources,
                        )
                    )

        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        resp = SearchResponse(
            query=norm_query,
            mode=mode,
            top_k=k_out,
            language_filter=None if lang_key == "all" else lang_key,
            total_chunks_indexed=len(self.chunks),
            cache_hit=False,
            timings_ms={
                "bm25_ms": bm25_ms,
                "dense_ms": dense_ms,
                "rrf_ms": rrf_ms,
                "rerank_ms": rerank_ms,
                "total_ms": total_ms,
            },
            results=results,
        )
        if use_cache:
            self.response_cache.put(cache_key, resp)
        return resp

    def stats(self) -> dict:
        """Return index statistics, language breakdown, and cache telemetry."""
        lang_counts: dict[str, int] = {}
        files: set[str] = set()
        for c in self.chunks:
            lang_counts[c.language] = lang_counts.get(c.language, 0) + 1
            files.add(c.file_path)

        return {
            "source_label": self.source_label,
            "total_files": len(files),
            "total_chunks": len(self.chunks),
            "vector_dim": self.dense.embedding_dim,
            "embedding_model": self.config.embedding_model,
            "reranker_model": self.config.reranker_model,
            "rrf_k": self.config.rrf_k,
            "index_time_ms": self.last_index_time_ms,
            "languages": lang_counts,
            "response_cache": self.response_cache.stats(),
            "embedding_cache": self.dense.query_emb_cache.stats(),
        }
