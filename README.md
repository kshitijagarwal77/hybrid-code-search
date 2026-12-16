---
title: CodeAtlas Hybrid Code Search
emoji: 🔍
colorFrom: indigo
colorTo: slate
sdk: docker
app_port: 7860
---

# CodeAtlas — AST-Aware Hybrid Code Search & Neural Reranking Engine

CodeAtlas is a two-stage code and technical documentation retrieval engine combining **AST-aware code chunking**, **identifier-splitting BM25**, **dense FAISS vector search (`BAAI/bge-small-en-v1.5`)**, **Reciprocal Rank Fusion (RRF)**, and **Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)**.

## Architecture

1. **AST & Structural Code Chunker (`backend/chunker.py`)**:
   - Uses Python's `ast` module to split code along function, async function, class, and method boundaries while preserving signatures and docstrings.
   - Splits TypeScript/JavaScript top-level declarations and Markdown heading sections with sliding-window fallback.
   - Code-aware tokenizer (`tokenize_code`) breaks `camelCase`, `PascalCase`, `snake_case`, and dot-paths into sub-tokens while boosting symbol signatures (`2x`).

2. **Dual Retrieval + RRF + Cross-Encoder (`backend/engine.py`)**:
   - **Sparse (`backend/sparse_bm25.py`)**: `BM25Okapi` (`k1=1.5, b=0.75`) over code-tokenized chunks.
   - **Dense (`backend/dense_faiss.py`)**: L2-normalized `BAAI/bge-small-en-v1.5` (384-d) embeddings indexed in `faiss.IndexFlatIP` with LRU query embedding cache (`backend/cache.py`).
   - **Fusion**: Reciprocal Rank Fusion (`1 / (60 + rank)`) merges sparse and dense lists without raw score calibration drift.
   - **Reranking (`backend/reranker.py`)**: `cross-encoder/ms-marco-MiniLM-L-6-v2` scores the top-12 fused candidates jointly on `(query, code_chunk)` and blends calibrated probabilities with normalized RRF priors.

3. **FastAPI + Next.js Workbench (`backend/main.py`, `frontend/`)**:
   - Interactive Search & Score Attribution (`BM25 #rank`, `Dense #rank`, `RRF score`, `Cross-Encoder %`, per-stage millisecond telemetry).
   - 4-Mode Side-by-Side Comparison (`POST /compare`).
   - Drag-and-drop `.zip` codebase upload with Zip-Slip & size-limit validation (`POST /index/upload`) and live IR benchmark dashboard (`GET /benchmarks`).

## Offline IR Benchmark Results (38 Queries across 46 Chunks / 22 Files)

Evaluated with response and embedding caches disabled (`use_cache=False`) across `lexical` (12), `semantic` (16), and `disambiguation` (10) queries:

| Mode | MRR@10 | Recall@5 | Recall@10 | NDCG@10 | MAP@10 | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.9057 | 0.9868 | 0.9868 | 0.9172 | 0.8956 | 0.08 | 0.11 |
| `dense` (`BAAI/bge-small-en-v1.5`) | 0.9252 | 0.9254 | 1.0000 | 0.9198 | 0.8859 | 12.45 | 13.39 |
| `hybrid_rrf` (`k=60`) | **0.9825** | **0.9868** | 0.9868 | **0.9650** | **0.9526** | **12.25** | **13.55** |
| `hybrid_rerank` (Blended Cross-Encoder) | **0.9825** | **0.9868** | 0.9868 | **0.9650** | **0.9526** | 417.71 | 465.32 |

*Key engineering takeaway:* Hybrid RRF lifts `MRR@10` by **+7.68 points over BM25** and **+5.73 points over Dense** (and semantic-category `MRR@10` from `0.8177`/`0.8224` to `0.9583`) at ~12ms p50 query latency, while LRU response caching drops repeated lookups to sub-millisecond latency.

## Running Locally

```bash
# 1. Start both FastAPI (port 8000) and Next.js (port 3000)
./scripts/start.sh

# 2. Run unit & API tests
.venv/bin/pytest -v tests

# 3. Run the 4-mode IR benchmark suite
.venv/bin/python scripts/run_benchmark.py
```
