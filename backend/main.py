"""FastAPI server exposing Hybrid Code Search, side-by-side ablation, indexing, and benchmarks."""

from __future__ import annotations

from contextlib import asynccontextmanager
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Literal
import zipfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import DATA_DIR, EngineConfig
from .corpus_builder import ensure_sample_corpus, load_eval_queries
from .engine import HybridSearchEngine, RetrievalMode, VALID_MODES
from .evaluator import evaluate_engine


BENCHMARK_RESULTS_PATH = DATA_DIR / "benchmark_results.json"
MAX_ZIP_BYTES = 25 * 1024 * 1024
MAX_EXTRACTED_BYTES = 50 * 1024 * 1024
MAX_ZIP_ENTRIES = 2000
IGNORED_ZIP_PARTS = {".git", "node_modules", ".venv", "__pycache__", ".next", "dist", "build"}


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=30)
    language: str | None = None
    use_cache: bool = True


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    language: str | None = None


class IndexResetRequest(BaseModel):
    target: Literal["sample_repo"] = "sample_repo"


def _safe_extract_zip(raw_bytes: bytes, dest_dir: Path) -> None:
    """Safely extract zip contents while preventing Zip Slip and Zip Bomb attacks."""
    dest_root = dest_dir.resolve()
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail="Invalid .zip archive") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise HTTPException(status_code=400, detail=f"Zip contains too many entries (max {MAX_ZIP_ENTRIES})")

        total_written = 0
        for info in infos:
            if info.is_dir():
                continue
            # Reject symlinks inside archives
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                continue

            rel_parts = Path(info.filename).parts
            if any(part in IGNORED_ZIP_PARTS for part in rel_parts):
                continue

            target = (dest_root / info.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise HTTPException(status_code=400, detail="Unsafe file path detected in zip archive")

            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                while chunk := src.read(65536):
                    total_written += len(chunk)
                    if total_written > MAX_EXTRACTED_BYTES:
                        raise HTTPException(status_code=413, detail="Extracted zip exceeds 50 MB limit")
                    dst.write(chunk)


engine = HybridSearchEngine(EngineConfig())


@asynccontextmanager
async def lifespan(_: FastAPI):
    repo_dir, _ = ensure_sample_corpus(DATA_DIR)
    engine.index_directory(repo_dir, source_label="sample_repo")
    yield


app = FastAPI(
    title="CodeAtlas Hybrid Search API",
    description="AST-aware BM25 + FAISS Dense + RRF Fusion + Cross-Encoder Reranking Engine",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_origin_regex=r"https://.*\.(vercel\.app|hf\.space|onrender\.com)",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "chunks_indexed": len(engine.chunks),
        "source_label": engine.source_label,
    }


@app.get("/stats")
def get_stats() -> dict:
    return engine.stats()


@app.get("/corpus")
def get_corpus() -> dict:
    files: dict[str, list[dict]] = {}
    for c in engine.chunks:
        files.setdefault(c.file_path, []).append(
            {
                "chunk_id": c.chunk_id,
                "symbol_name": c.symbol_name,
                "symbol_type": c.symbol_type,
                "language": c.language,
                "start_line": c.start_line,
                "end_line": c.end_line,
            }
        )
    return {
        "source_label": engine.source_label,
        "total_files": len(files),
        "total_chunks": len(engine.chunks),
        "files": [{"file_path": fp, "chunks": items} for fp, items in sorted(files.items())],
    }


@app.post("/search")
def search_code(req: SearchRequest) -> dict:
    if not engine.chunks:
        raise HTTPException(status_code=503, detail="Index is empty")
    resp = engine.search(
        query=req.query,
        mode=req.mode,
        top_k=req.top_k,
        language_filter=req.language,
        use_cache=req.use_cache,
    )
    return resp.to_dict()


@app.post("/compare")
def compare_modes(req: CompareRequest) -> dict:
    if not engine.chunks:
        raise HTTPException(status_code=503, detail="Index is empty")
    comparisons: dict[str, dict] = {}
    for mode in VALID_MODES:
        comparisons[mode] = engine.search(
            query=req.query,
            mode=mode,
            top_k=req.top_k,
            language_filter=req.language,
            use_cache=False,
        ).to_dict()
    return {"query": req.query, "top_k": req.top_k, "comparisons": comparisons}


@app.post("/index")
def reindex(_: IndexResetRequest | None = None) -> dict:
    repo_dir, _ = ensure_sample_corpus(DATA_DIR)
    return engine.index_directory(repo_dir, source_label="sample_repo")


@app.post("/index/upload")
async def upload_zip(file: UploadFile = File(...)) -> dict:
    filename = file.filename or "repository.zip"
    if not filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a .zip archive")

    raw_bytes = await file.read(MAX_ZIP_BYTES + 1)
    if len(raw_bytes) > MAX_ZIP_BYTES:
        raise HTTPException(status_code=413, detail="Zip archive exceeds 25 MB limit")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        _safe_extract_zip(raw_bytes, tmp_path)
        source_label = Path(filename).stem or "uploaded_zip"
        stats = engine.index_directory(tmp_path, source_label=source_label)

    if stats["total_chunks"] == 0:
        repo_dir, _ = ensure_sample_corpus(DATA_DIR)
        engine.index_directory(repo_dir, source_label="sample_repo")
        raise HTTPException(
            status_code=400,
            detail="No supported (.py, .ts, .tsx, .js, .jsx, .md) files found in zip archive",
        )
    return stats


@app.get("/benchmarks")
def get_benchmarks() -> dict:
    if BENCHMARK_RESULTS_PATH.exists():
        return json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
    return run_benchmarks()


@app.post("/benchmarks/run")
def run_benchmarks() -> dict:
    repo_dir, eval_path = ensure_sample_corpus(DATA_DIR)
    bench_engine = engine
    if engine.source_label != "sample_repo":
        bench_engine = HybridSearchEngine(engine.config)
        bench_engine.index_directory(repo_dir, source_label="sample_repo")
    queries = load_eval_queries(eval_path)
    report = evaluate_engine(bench_engine, queries)
    BENCHMARK_RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
