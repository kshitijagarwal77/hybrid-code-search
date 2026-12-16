"""CLI runner to build sample corpus index and run 4-mode IR evaluation benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import DATA_DIR, EngineConfig
from backend.corpus_builder import ensure_sample_corpus, load_eval_queries
from backend.engine import HybridSearchEngine
from backend.evaluator import evaluate_engine


def main() -> None:
    repo_dir, eval_path = ensure_sample_corpus(DATA_DIR)
    engine = HybridSearchEngine(EngineConfig())
    stats = engine.index_directory(repo_dir, source_label="sample_repo")
    print(
        f"Indexed {stats['total_chunks']} chunks across {stats['total_files']} files "
        f"in {stats['index_time_ms']} ms (dim={stats['vector_dim']})."
    )

    queries = load_eval_queries(eval_path)
    report = evaluate_engine(engine, queries)
    out_path = DATA_DIR / "benchmark_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Retrieval Ablation Benchmark ===")
    print(
        f"{'Mode':<15} {'MRR@10':>8} {'R@5':>8} {'R@10':>8} {'NDCG@10':>9} "
        f"{'MAP@10':>8} {'p50(ms)':>9} {'p95(ms)':>9}"
    )
    print("-" * 82)
    for row in report["modes"]:
        print(
            f"{row['mode']:<15} {row['mrr_at_10']:>8.4f} {row['recall_at_5']:>8.4f} "
            f"{row['recall_at_10']:>8.4f} {row['ndcg_at_10']:>9.4f} "
            f"{row['map_at_10']:>8.4f} {row['p50_latency_ms']:>9.2f} {row['p95_latency_ms']:>9.2f}"
        )

    print(f"\nSaved full benchmark report to {out_path}")


if __name__ == "__main__":
    main()
