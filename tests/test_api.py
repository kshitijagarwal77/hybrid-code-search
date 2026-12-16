"""FastAPI endpoint integration tests using TestClient with stubbed neural encoders."""

import io
from pathlib import Path
import sys
import zipfile
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import backend.main as api_main
from tests.test_engine import _StubCrossEncoder, _StubModel


def test_api_endpoints_end_to_end():
    api_main.engine.dense._model = _StubModel()
    api_main.engine.reranker._model = _StubCrossEncoder()

    with TestClient(api_main.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["chunks_indexed"] > 30

        stats = client.get("/stats")
        assert stats.status_code == 200
        assert stats.json()["total_chunks"] > 30

        corpus = client.get("/corpus")
        assert corpus.status_code == 200
        assert corpus.json()["total_files"] >= 15

        search = client.post(
            "/search",
            json={"query": "verify webhook signature sha256", "mode": "hybrid_rerank", "top_k": 3},
        )
        assert search.status_code == 200
        data = search.json()
        assert len(data["results"]) == 3
        assert data["results"][0]["symbol_name"] == "verify_webhook_signature"

        compare = client.post(
            "/compare",
            json={"query": "O(1) LRU cache eviction", "top_k": 3},
        )
        assert compare.status_code == 200
        assert set(compare.json()["comparisons"].keys()) == {
            "bm25",
            "dense",
            "hybrid_rrf",
            "hybrid_rerank",
        }


def test_zip_upload_and_safety_checks():
    api_main.engine.dense._model = _StubModel()
    api_main.engine.reranker._model = _StubCrossEncoder()

    # Build a valid in-memory .zip archive
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "demo_app/payments.py",
            'def calculate_stripe_fee(amount_cents: int) -> int:\n    """Compute processing fee."""\n    return int(amount_cents * 0.029) + 30\n',
        )
    buf.seek(0)

    # Build an unsafe Zip Slip archive
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../../outside_escape.py", "print('bad')")
    bad_buf.seek(0)

    with TestClient(api_main.app) as client:
        upload = client.post(
            "/index/upload",
            files={"file": ("demo_repo.zip", buf.getvalue(), "application/zip")},
        )
        assert upload.status_code == 200
        body = upload.json()
        assert body["source_label"] == "demo_repo"
        assert body["total_chunks"] == 1

        search = client.post(
            "/search",
            json={"query": "stripe processing fee", "mode": "bm25", "top_k": 3},
        )
        assert search.status_code == 200
        assert search.json()["results"][0]["symbol_name"] == "calculate_stripe_fee"

        traversal = client.post(
            "/index/upload",
            files={"file": ("evil.zip", bad_buf.getvalue(), "application/zip")},
        )
        assert traversal.status_code == 400
        assert "Unsafe file path" in traversal.json()["detail"]

        reset = client.post("/index", json={"target": "sample_repo"})
        assert reset.status_code == 200
        assert reset.json()["source_label"] == "sample_repo"
