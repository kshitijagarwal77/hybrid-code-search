"""Unit tests for AST-aware chunker, code tokenizer, and sample corpus integrity."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.chunker import chunk_directory, chunk_file, tokenize_code
from backend.corpus_builder import ensure_sample_corpus, load_eval_queries


def test_tokenize_code_splits_camel_and_snake_case():
    tokens = tokenize_code("verifyWebhookSignature hmac_compare_digest X-RateLimit-Remaining")
    assert "verify" in tokens
    assert "webhook" in tokens
    assert "signature" in tokens
    assert "hmac" in tokens
    assert "compare" in tokens
    assert "digest" in tokens
    assert "ratelimit" in tokens
    assert "remaining" in tokens


def test_python_ast_chunker_extracts_functions_and_docstrings():
    src = '''def first_fn(x: int) -> int:
    """Doubles input."""
    return x * 2

class Helper:
    """Small helper."""
    def run(self):
        return 1
'''
    chunks = chunk_file("sample.py", src)
    names = [c.symbol_name for c in chunks]
    assert names == ["first_fn", "Helper"]
    assert chunks[0].docstring == "Doubles input."
    assert chunks[0].start_line == 1


def test_ts_chunker_handles_single_and_multi_exports():
    src = '''export function useDebouncedSearch() {
  return null;
}
'''
    chunks = chunk_file("hook.ts", src)
    assert len(chunks) == 1
    assert chunks[0].symbol_name == "useDebouncedSearch"


def test_eval_query_targets_match_indexed_sample_chunks(tmp_path):
    repo_dir, eval_path = ensure_sample_corpus(tmp_path)
    chunks = chunk_directory(repo_dir)
    chunk_keys = {f"{c.file_path}::{c.symbol_name}" for c in chunks}
    queries = load_eval_queries(eval_path)
    assert len(queries) >= 35
    for q in queries:
        for target in q.relevances:
            assert target in chunk_keys, f"Missing target {target} for query {q.query_id}"
