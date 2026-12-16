"""Configuration settings for the hybrid search and reranking engine."""

from pathlib import Path
from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = PROJECT_ROOT / ".index_cache"


class EngineConfig(BaseModel):
    """Runtime configuration for indexing, retrieval, fusion, reranking, and caching."""

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    rrf_k: int = 60
    bm25_weight: float = 1.0
    dense_weight: float = 1.0
    candidate_pool_k: int = 20
    rerank_pool_k: int = 12
    default_top_k: int = 5
    cache_max_entries: int = 256
    max_chunk_lines: int = 70
    chunk_overlap_lines: int = 10
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
