"""Creates and loads a realistic multi-language codebase corpus and IR evaluation benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from .config import DATA_DIR
from .evaluator import EvalQuery


SAMPLE_FILES: dict[str, str] = {
    "auth/jwt_tokens.py": '''"""JWT creation, validation, and key rotation helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time


def sign_jwt_hs256(payload: dict, secret: str, ttl_seconds: int = 3600) -> str:
    """Create a signed HS256 JWT with issued-at and expiration claims."""
    now = int(time.time())
    body = {**payload, "iat": now, "exp": now + ttl_seconds}
    header_b64 = base64.urlsafe_b64encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode()
    ).rstrip(b"=")
    payload_b64 = base64.urlsafe_b64encode(
        json.dumps(body, separators=(",", ":")).encode()
    ).rstrip(b"=")
    signing_input = header_b64 + b"." + payload_b64
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).rstrip(b"=")
    return (signing_input + b"." + sig_b64).decode("ascii")


def verify_jwt_hs256(token: str, secret: str, leeway_seconds: int = 10) -> dict:
    """Decode and validate an HS256 token signature and expiration window."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT format")
    signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    padded_sig = parts[2] + "=" * (-len(parts[2]) % 4)
    actual_sig = base64.urlsafe_b64decode(padded_sig.encode("ascii"))
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("Invalid token signature")
    padded_payload = parts[1] + "=" * (-len(parts[1]) % 4)
    claims = json.loads(base64.urlsafe_b64decode(padded_payload.encode("ascii")))
    if int(claims.get("exp", 0)) + leeway_seconds < int(time.time()):
        raise ValueError("Token expired")
    return claims
''',
    "auth/webhooks.py": '''"""Webhook cryptographic authenticity and replay-attack protection."""

from __future__ import annotations

import hashlib
import hmac
import time


def verify_webhook_signature(
    raw_body: bytes,
    signature_header: str,
    timestamp_header: str,
    signing_secret: str,
    max_skew_seconds: int = 300,
) -> bool:
    """Verify HMAC-SHA256 webhook signature with constant-time comparison and replay window."""
    try:
        ts = int(timestamp_header)
    except ValueError:
        return False

    if abs(int(time.time()) - ts) > max_skew_seconds:
        return False

    signed_payload = f"{ts}.".encode("utf-8") + raw_body
    expected_hex = hmac.new(
        signing_secret.encode("utf-8"), signed_payload, hashlib.sha256
    ).hexdigest()
    provided_hex = signature_header.removeprefix("sha256=").strip()
    return hmac.compare_digest(expected_hex, provided_hex)


def hash_api_key(raw_key: str, pepper: str) -> str:
    """Compute keyed SHA-256 digest for storing long-lived API tokens at rest."""
    return hmac.new(pepper.encode("utf-8"), raw_key.encode("utf-8"), hashlib.sha256).hexdigest()
''',
    "resilience/rate_limiter.py": '''"""Traffic shaping and API quota enforcement algorithms."""

from __future__ import annotations

from collections import deque
import time


class TokenBucketLimiter:
    """Smooth burst-tolerant rate limiter refilling capacity continuously over time."""

    def __init__(self, capacity: float, refill_per_sec: float) -> None:
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, client_id: str, cost: float = 1.0) -> tuple[bool, float]:
        """Consume tokens for client_id and return (allowed, remaining_tokens)."""
        now = time.monotonic()
        tokens, last_ts = self._buckets.get(client_id, (self.capacity, now))
        elapsed = max(0.0, now - last_ts)
        tokens = min(self.capacity, tokens + elapsed * self.refill_per_sec)
        if tokens < cost:
            self._buckets[client_id] = (tokens, now)
            return False, tokens
        tokens -= cost
        self._buckets[client_id] = (tokens, now)
        return True, tokens


class SlidingWindowCounter:
    """Exact per-client sliding window limiter tracking request timestamps in a deque."""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = {}

    def check_and_record(self, client_id: str) -> tuple[bool, dict[str, int]]:
        """Record an incoming request and compute X-RateLimit-Remaining headers."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        q = self._events.setdefault(client_id, deque())
        while q and q[0] <= cutoff:
            q.popleft()

        if len(q) >= self.max_requests:
            retry_after = max(1, int(q[0] + self.window_seconds - now))
            return False, {"X-RateLimit-Remaining": 0, "Retry-After": retry_after}

        q.append(now)
        remaining = max(0, self.max_requests - len(q))
        return True, {"X-RateLimit-Remaining": remaining, "Retry-After": 0}
''',
    "resilience/circuit_breaker.py": '''"""Fault-tolerance primitives for unstable downstream RPCs."""

from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")


class CircuitOpenError(RuntimeError):
    """Raised when calls are short-circuited while downstream dependency recovers."""


class CircuitBreaker:
    """Three-state circuit breaker (closed, open, half-open) preventing cascading outages."""

    def __init__(self, failure_threshold: int = 5, recovery_timeout_s: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.state = "CLOSED"
        self.failures = 0
        self.opened_at = 0.0

    def call(self, fn: Callable[[], T]) -> T:
        """Execute fn or fail fast if failure threshold tripped the breaker."""
        now = time.monotonic()
        if self.state == "OPEN":
            if now - self.opened_at < self.recovery_timeout_s:
                raise CircuitOpenError("Downstream dependency isolated; fast-failing")
            self.state = "HALF_OPEN"

        try:
            result = fn()
        except Exception:
            self.failures += 1
            if self.failures >= self.failure_threshold or self.state == "HALF_OPEN":
                self.state = "OPEN"
                self.opened_at = now
            raise

        self.failures = 0
        self.state = "CLOSED"
        return result


def retry_with_exponential_backoff(
    fn: Callable[[], T],
    max_attempts: int = 4,
    base_delay_s: float = 0.2,
    max_delay_s: float = 8.0,
) -> T:
    """Retry transient failures with full jitter to avoid synchronized retry storms."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt == max_attempts - 1:
                break
            cap = min(max_delay_s, base_delay_s * (2**attempt))
            time.sleep(random.uniform(0.0, cap))
    assert last_exc is not None
    raise last_exc
''',
    "cache/lru_ttl.py": '''"""O(1) in-memory caches with eviction, expiration, and stampede protection."""

from __future__ import annotations

from threading import Lock
import time
from typing import Callable, Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class _Node(Generic[K, V]):
    __slots__ = ("key", "value", "expires_at", "prev", "next")

    def __init__(self, key: K, value: V, expires_at: float | None) -> None:
        self.key = key
        self.value = value
        self.expires_at = expires_at
        self.prev: _Node[K, V] | None = None
        self.next: _Node[K, V] | None = None


class LRUCacheO1(Generic[K, V]):
    """Doubly-linked-list + hash-map cache supporting O(1) get/put and lazy TTL."""

    def __init__(self, capacity: int = 128) -> None:
        self.capacity = max(1, capacity)
        self._map: dict[K, _Node[K, V]] = {}
        self._head: _Node[K, V] = _Node(None, None, None)  # type: ignore[arg-type]
        self._tail: _Node[K, V] = _Node(None, None, None)  # type: ignore[arg-type]
        self._head.next = self._tail
        self._tail.prev = self._head

    def _unlink(self, node: _Node[K, V]) -> None:
        if node.prev and node.next:
            node.prev.next = node.next
            node.next.prev = node.prev

    def _insert_front(self, node: _Node[K, V]) -> None:
        first = self._head.next
        node.prev = self._head
        node.next = first
        self._head.next = node
        if first:
            first.prev = node

    def get(self, key: K) -> V | None:
        """Fetch key in O(1) time and promote node to most-recently-used."""
        node = self._map.get(key)
        if node is None:
            return None
        if node.expires_at is not None and time.monotonic() > node.expires_at:
            self._unlink(node)
            del self._map[key]
            return None
        self._unlink(node)
        self._insert_front(node)
        return node.value

    def put(self, key: K, value: V, ttl_seconds: float | None = None) -> None:
        """Insert or update entry in O(1) time, evicting LRU tail when at capacity."""
        exp = (time.monotonic() + ttl_seconds) if ttl_seconds is not None else None
        if key in self._map:
            node = self._map[key]
            node.value = value
            node.expires_at = exp
            self._unlink(node)
            self._insert_front(node)
            return

        node = _Node(key, value, exp)
        self._map[key] = node
        self._insert_front(node)
        if len(self._map) > self.capacity:
            lru = self._tail.prev
            if lru and lru is not self._head:
                self._unlink(lru)
                del self._map[lru.key]


class SingleFlightCoalescer:
    """Suppress duplicate concurrent computations on cache miss (thundering herd guard)."""

    def __init__(self) -> None:
        self._inflight: dict[str, Lock] = {}
        self._guard = Lock()

    def do(self, key: str, loader: Callable[[], V]) -> V:
        """Ensure only one caller executes loader(key) concurrently for hot keys."""
        with self._guard:
            key_lock = self._inflight.setdefault(key, Lock())
        with key_lock:
            try:
                return loader()
            finally:
                with self._guard:
                    self._inflight.pop(key, None)
''',
    "storage/connection_pool.py": '''"""Lightweight bounded database connection pool and cursor pagination."""

from __future__ import annotations

import base64
import json
from queue import Empty, LifoQueue
from contextlib import contextmanager
from typing import Callable, Iterator, TypeVar

Conn = TypeVar("Conn")


class BoundedConnectionPool:
    """Thread-safe LIFO pool reusing warm connections under high concurrency."""

    def __init__(self, factory: Callable[[], Conn], max_size: int = 10) -> None:
        self._factory = factory
        self._max_size = max_size
        self._pool: LifoQueue[Conn] = LifoQueue(maxsize=max_size)
        self._created = 0

    @contextmanager
    def acquire(self, timeout_s: float = 2.0) -> Iterator[Conn]:
        """Borrow a connection and return it cleanly even when queries fail."""
        try:
            conn = self._pool.get_nowait()
        except Empty:
            if self._created < self._max_size:
                self._created += 1
                conn = self._factory()
            else:
                conn = self._pool.get(timeout=timeout_s)
        try:
            yield conn
        finally:
            try:
                self._pool.put_nowait(conn)
            except Exception:
                pass


def encode_keyset_cursor(last_created_at: str, last_id: int) -> str:
    """Encode composite keyset pagination cursor avoiding OFFSET performance degradation."""
    raw = json.dumps({"ts": last_created_at, "id": last_id}).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_keyset_cursor(cursor: str) -> tuple[str, int]:
    """Decode opaque keyset cursor into (timestamp, row_id) seek bounds."""
    data = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")))
    return str(data["ts"]), int(data["id"])
''',
    "ml/evaluation_metrics.py": '''"""Information retrieval and classification evaluation helpers."""

from __future__ import annotations

import math
import numpy as np


def compute_cosine_similarity_matrix(queries: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """L2-normalize embeddings and compute pairwise cosine similarity via dot product."""
    q_norm = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    d_norm = docs / np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
    return q_norm @ d_norm.T


def compute_ndcg_at_k(relevances: list[int], ideal_relevances: list[int], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain evaluating graded ranking quality at cutoff k."""
    def _dcg(vals: list[int]) -> float:
        return sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(vals[:k], start=1) if rel > 0)

    idcg = _dcg(sorted(ideal_relevances, reverse=True))
    return (_dcg(relevances) / idcg) if idcg > 0 else 0.0


def compute_reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse heterogeneous ranked lists without score calibration via 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def compute_pr_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Area under precision-recall curve for imbalanced binary classification."""
    order = np.argsort(-y_scores)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(np.sum(y_true)), 1)
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))
''',
    "ml/training_loop.py": '''"""Mini-batch optimization, early stopping, and gradient clipping utilities."""

from __future__ import annotations

import numpy as np


def train_logistic_regression_sgd(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.05,
    l2_reg: float = 1e-4,
    epochs: int = 40,
    batch_size: int = 32,
) -> tuple[np.ndarray, float]:
    """Fit binary logistic classifier with mini-batch SGD and L2 weight decay."""
    n_samples, n_features = X.shape
    weights = np.zeros(n_features, dtype=np.float64)
    bias = 0.0

    for _ in range(epochs):
        perm = np.random.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X[idx], y[idx]
            logits = np.clip(xb @ weights + bias, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            err = probs - yb
            grad_w = (xb.T @ err) / len(idx) + l2_reg * weights
            grad_b = float(np.mean(err))
            weights -= lr * grad_w
            bias -= lr * grad_b

    return weights, bias


class EarlyStoppingMonitor:
    """Halt training when validation loss stops improving past patience epochs."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.wait = 0

    def step(self, val_loss: float) -> bool:
        """Update monitor and return True when training should terminate."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.wait = 0
            return False
        self.wait += 1
        return self.wait >= self.patience
''',
    "algorithms/graph_search.py": '''"""Shortest-path and topological dependency resolution algorithms."""

from __future__ import annotations

from collections import deque
import heapq


def dijkstra_shortest_paths(
    graph: dict[str, list[tuple[str, float]]],
    source: str,
) -> dict[str, float]:
    """Compute single-source shortest path distances on non-negative weighted graphs."""
    dist: dict[str, float] = {source: 0.0}
    pq: list[tuple[float, str]] = [(0.0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, weight in graph.get(u, []):
            nd = d + weight
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def kahn_topological_sort(dependencies: dict[str, list[str]]) -> list[str]:
    """Order DAG tasks respecting build dependencies and detect dependency cycles."""
    indegree: dict[str, int] = {node: 0 for node in dependencies}
    reverse_adj: dict[str, list[str]] = {node: [] for node in dependencies}
    for task, prereqs in dependencies.items():
        for p in prereqs:
            indegree.setdefault(p, 0)
            reverse_adj.setdefault(p, []).append(task)
            indegree[task] += 1

    queue = deque([n for n, deg in indegree.items() if deg == 0])
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in reverse_adj.get(cur, []):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(indegree):
        raise ValueError("Cycle detected in task dependency graph")
    return order
''',
    "algorithms/text_indexing.py": '''"""Prefix autocomplete trie and identifier tokenization helpers."""

from __future__ import annotations

import re


class AutocompleteTrie:
    """Prefix tree storing ranked search completions with top-k traversal."""

    def __init__(self) -> None:
        self._children: dict[str, dict] = {}

    def insert(self, term: str, weight: int = 1) -> None:
        """Register term with popularity score for prefix suggestions."""
        node = self._children
        for ch in term.lower():
            node = node.setdefault(ch, {})
        node["$"] = node.get("$", 0) + weight

    def suggest(self, prefix: str, limit: int = 5) -> list[tuple[str, int]]:
        """Collect up to limit terms starting with prefix ranked by weight."""
        node = self._children
        for ch in prefix.lower():
            if ch not in node:
                return []
            node = node[ch]

        matches: list[tuple[str, int]] = []

        def dfs(curr: dict, path: str) -> None:
            if "$" in curr:
                matches.append((path, int(curr["$"])))
            for k, nxt in curr.items():
                if k != "$":
                    dfs(nxt, path + k)

        dfs(node, prefix.lower())
        matches.sort(key=lambda item: item[1], reverse=True)
        return matches[:limit]


def split_identifier_subtokens(identifier: str) -> list[str]:
    """Break camelCase, PascalCase, and snake_case symbols into normalized keywords."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\\1 \\2", identifier)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\\1 \\2", spaced)
    return [tok.lower() for tok in re.split(r"[^A-Za-z0-9]+", spaced) if tok]
''',
    "queue/worker_pool.py": '''"""Background task scheduling, dead-letter routing, and idempotency guards."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any


@dataclass(slots=True)
class JobEnvelope:
    """Serializable background job payload with retry counter."""

    job_id: str
    task_name: str
    payload: dict[str, Any]
    attempts: int = 0
    max_attempts: int = 3
    idempotency_key: str | None = None
    enqueued_at: float = field(default_factory=time.time)


class InMemoryDeadLetterQueue:
    """Buffers jobs with retry exhaustion and deduplicates idempotent submissions."""

    def __init__(self) -> None:
        self._pending: deque[JobEnvelope] = deque()
        self._dead_letter: list[tuple[JobEnvelope, str]] = []
        self._seen_keys: set[str] = set()

    def enqueue(self, job: JobEnvelope) -> bool:
        """Accept job unless idempotency_key was already processed."""
        if job.idempotency_key and job.idempotency_key in self._seen_keys:
            return False
        if job.idempotency_key:
            self._seen_keys.add(job.idempotency_key)
        self._pending.append(job)
        return True

    def fail_or_requeue(self, job: JobEnvelope, error_reason: str) -> str:
        """Requeue transient failures or route exhausted jobs to dead-letter storage."""
        job.attempts += 1
        if job.attempts < job.max_attempts:
            self._pending.append(job)
            return "REQUEUED"
        self._dead_letter.append((job, error_reason))
        return "DEAD_LETTERED"
''',
    "frontend/useDebouncedSearch.ts": '''/**
 * React hook for debouncing rapid search keystrokes and cancelling stale fetches.
 */
import { useEffect, useRef, useState } from "react";

export function useDebouncedSearch<T>(
  query: string,
  fetcher: (q: string, signal: AbortSignal) => Promise<T>,
  delayMs: number = 220
) {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const trimmed = query.trim();
    if (!trimmed) {
      setData(null);
      return;
    }
    const timer = setTimeout(async () => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      setLoading(true);
      setError(null);
      try {
        const res = await fetcher(trimmed, controller.signal);
        setData(res);
      } catch (err: unknown) {
        if ((err as Error).name !== "AbortError") {
          setError((err as Error).message);
        }
      } finally {
        setLoading(false);
      }
    }, delayMs);

    return () => clearTimeout(timer);
  }, [query, delayMs]);

  return { data, loading, error };
}
''',
    "frontend/optimisticUpdate.ts": '''/**
 * Client-side optimistic mutation helper with rollback snapshot on API failure.
 */
export interface OptimisticResult<T> {
  nextState: T;
  committed: boolean;
}

export async function applyOptimisticMutation<T>(
  currentState: T,
  optimisticTransform: (prev: T) => T,
  applyUi: (state: T) => void,
  remoteMutation: () => Promise<void>
): Promise<OptimisticResult<T>> {
  const snapshot = structuredClone(currentState);
  const predicted = optimisticTransform(currentState);
  applyUi(predicted);
  try {
    await remoteMutation();
    return { nextState: predicted, committed: true };
  } catch (err) {
    applyUi(snapshot);
    throw err;
  }
}
''',
    "docs/retrieval_architecture.md": '''# Hybrid Retrieval Architecture

## Two-Stage Retrieval Pipeline
Modern developer search requires combining sparse lexical precision with dense semantic recall. Exact symbol names, HTTP headers, and error codes match strongly via BM25, while natural-language questions require neural bi-encoder embeddings indexed in FAISS.

## Reciprocal Rank Fusion
Reciprocal Rank Fusion (RRF) merges ranked candidate lists from sparse and dense retrievers using `1 / (k + rank)` with `k = 60`. Because RRF relies purely on rank positions rather than uncalibrated raw logits, BM25 and cosine similarities blend cleanly without score normalization drift.

## Cross-Encoder Reranking
Bi-encoders embed queries and code independently, trading cross-token attention for sub-10ms vector lookup. A second-stage Cross-Encoder processes `(query, candidate)` pairs jointly with full self-attention over the top 12 fused candidates to resolve subtle disambiguations like token bucket vs sliding window rate limiters.
''',
    "docs/api_security.md": '''# API Security and Resilience Checklist

## Preventing Timing Side Channels
Never compare cryptographic digests, webhook signatures, or bearer tokens with Python `==` or standard string equality. Always use `hmac.compare_digest` so execution time does not leak prefix matches to attackers.

## Protecting Downstream Services
Configure timeouts, exponential backoff with full jitter, and a circuit breaker around external RPC dependencies. When upstream latency spikes or error rates climb, fail fast in the OPEN state and coalesce concurrent cache-miss lookups using single-flight locking.
''',
    "auth/oauth_pkce.py": '''"""OAuth 2.0 PKCE verifier generation and state CSRF protection."""

from __future__ import annotations

import base64
import hashlib
import secrets


def generate_pkce_pair(byte_length: int = 32) -> tuple[str, str]:
    """Create a cryptographic code_verifier and S256 code_challenge for public clients."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(byte_length)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def verify_oauth_state(expected_state: str, received_state: str) -> bool:
    """Validate OAuth redirect state parameter using constant-time equality."""
    return secrets.compare_digest(expected_state, received_state)
''',
    "resilience/bulkhead.py": '''"""Concurrency isolation bulkheads and bounded timeout execution."""

from __future__ import annotations

from threading import BoundedSemaphore
from typing import Callable, TypeVar

T = TypeVar("T")


class BulkheadRejectedError(RuntimeError):
    """Raised when a subsystem exceeds its isolated concurrency slot budget."""


class BulkheadSemaphore:
    """Limits maximum concurrent executions per tenant or downstream pool."""

    def __init__(self, max_concurrent: int = 8) -> None:
        self._sem = BoundedSemaphore(max_concurrent)

    def run(self, fn: Callable[[], T]) -> T:
        """Acquire an execution slot immediately or reject without queuing."""
        acquired = self._sem.acquire(blocking=False)
        if not acquired:
            raise BulkheadRejectedError("Concurrency bulkhead saturated")
        try:
            return fn()
        finally:
            self._sem.release()
''',
    "storage/migrations.py": '''"""Forward-only SQLite schema migration runner with checksum verification."""

from __future__ import annotations

import hashlib
import sqlite3


def apply_sql_migrations(conn: sqlite3.Connection, migrations: list[tuple[str, str]]) -> list[str]:
    """Execute unapplied (version, sql) migrations inside transactions and verify checksums."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, sha256 TEXT NOT NULL)"
    )
    applied_rows = {
        row[0]: row[1] for row in conn.execute("SELECT version, sha256 FROM schema_migrations")
    }
    newly_applied: list[str] = []
    for version, sql in migrations:
        digest = hashlib.sha256(sql.encode("utf-8")).hexdigest()
        if version in applied_rows:
            if applied_rows[version] != digest:
                raise RuntimeError(f"Checksum mismatch for applied migration {version}")
            continue
        with conn:
            conn.executescript(sql)
            conn.execute(
                "INSERT INTO schema_migrations (version, sha256) VALUES (?, ?)",
                (version, digest),
            )
        newly_applied.append(version)
    return newly_applied
''',
    "ml/vector_quantization.py": '''"""Scalar int8 vector quantization to compress dense embedding memory footprint."""

from __future__ import annotations

import numpy as np


class Int8ScalarQuantizer:
    """Compress float32 embeddings 4x into signed int8 using min-max affine scaling."""

    def __init__(self) -> None:
        self.mins: np.ndarray | None = None
        self.scales: np.ndarray | None = None

    def fit_transform(self, vectors: np.ndarray) -> np.ndarray:
        """Calibrate per-dimension ranges and quantize vectors to int8."""
        self.mins = vectors.min(axis=0)
        maxs = vectors.max(axis=0)
        self.scales = np.maximum((maxs - self.mins) / 255.0, 1e-8)
        scaled = np.round((vectors - self.mins) / self.scales) - 128.0
        return np.clip(scaled, -128, 127).astype(np.int8)

    def dequantize(self, quantized: np.ndarray) -> np.ndarray:
        """Reconstruct approximate float32 embeddings from int8 storage."""
        assert self.mins is not None and self.scales is not None
        return (quantized.astype(np.float32) + 128.0) * self.scales + self.mins
''',
    "algorithms/bloom_filter.py": '''"""Space-efficient probabilistic set membership filter."""

from __future__ import annotations

import hashlib
import math


class BloomFilter:
    """Bit-array probabilistic filter with configurable false-positive rate."""

    def __init__(self, expected_items: int = 1000, false_positive_rate: float = 0.01) -> None:
        m = -expected_items * math.log(false_positive_rate) / (math.log(2) ** 2)
        self.bit_size = max(64, int(math.ceil(m)))
        self.num_hashes = max(1, int(round((self.bit_size / expected_items) * math.log(2))))
        self._bits = bytearray((self.bit_size + 7) // 8)

    def _positions(self, item: str) -> list[int]:
        h1 = int.from_bytes(hashlib.blake2b(item.encode(), digest_size=8).digest(), "big")
        h2 = int.from_bytes(hashlib.sha256(item.encode()).digest()[:8], "big")
        return [(h1 + i * h2) % self.bit_size for i in range(self.num_hashes)]

    def add(self, item: str) -> None:
        """Insert item into bitset using double hashing."""
        for pos in self._positions(item):
            self._bits[pos >> 3] |= 1 << (pos & 7)

    def __contains__(self, item: str) -> bool:
        """Return False if definitely absent, or True if probably present."""
        return all((self._bits[pos >> 3] >> (pos & 7)) & 1 for pos in self._positions(item))
''',
    "algorithms/disjoint_set.py": '''"""Union-Find data structure with path compression and union by rank."""

from __future__ import annotations


class DisjointSetUnion:
    """Tracks connected components dynamically with near-O(alpha(N)) merges."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n
        self.components = n

    def find(self, x: int) -> int:
        """Return root representative while flattening tree paths."""
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: int, b: int) -> bool:
        """Merge sets containing a and b; return True if a new merge occurred."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.components -= 1
        return True
''',
    "frontend/retryFetch.ts": '''/**
 * Resilient browser fetch wrapper with AbortSignal timeout and idempotent retry.
 */
export async function fetchWithTimeoutRetry(
  url: string,
  options: RequestInit = {},
  timeoutMs: number = 4000,
  retries: number = 2
): Promise<Response> {
  for (let attempt = 0; attempt <= retries; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(url, { ...options, signal: controller.signal });
      if (response.ok || (response.status < 500 && response.status !== 429)) {
        return response;
      }
      if (attempt === retries) return response;
    } catch (err) {
      if (attempt === retries) throw err;
    } finally {
      clearTimeout(timer);
    }
    await new Promise((r) => setTimeout(r, 150 * Math.pow(2, attempt)));
  }
  throw new Error("Exhausted retry budget");
}
''',
}


EVAL_QUERIES: list[dict] = [
    # --- Lexical / exact symbol & protocol queries (BM25 + RRF territory) ---
    {
        "query_id": "lex_01",
        "query": "verify_webhook_signature sha256 max_skew_seconds",
        "category": "lexical",
        "relevances": {"auth/webhooks.py::verify_webhook_signature": 2},
    },
    {
        "query_id": "lex_02",
        "query": "X-RateLimit-Remaining Retry-After sliding window",
        "category": "lexical",
        "relevances": {"resilience/rate_limiter.py::SlidingWindowCounter": 2},
    },
    {
        "query_id": "lex_03",
        "query": "sign_jwt_hs256 ttl_seconds iat exp",
        "category": "lexical",
        "relevances": {"auth/jwt_tokens.py::sign_jwt_hs256": 2},
    },
    {
        "query_id": "lex_04",
        "query": "kahn_topological_sort indegree cycle detected",
        "category": "lexical",
        "relevances": {"algorithms/graph_search.py::kahn_topological_sort": 2},
    },
    {
        "query_id": "lex_05",
        "query": "compute_ndcg_at_k idcg log2",
        "category": "lexical",
        "relevances": {"ml/evaluation_metrics.py::compute_ndcg_at_k": 2},
    },
    {
        "query_id": "lex_06",
        "query": "useDebouncedSearch AbortController delayMs",
        "category": "lexical",
        "relevances": {"frontend/useDebouncedSearch.ts::useDebouncedSearch": 2},
    },
    {
        "query_id": "lex_07",
        "query": "BoundedConnectionPool LifoQueue acquire",
        "category": "lexical",
        "relevances": {"storage/connection_pool.py::BoundedConnectionPool": 2},
    },
    {
        "query_id": "lex_08",
        "query": "InMemoryDeadLetterQueue idempotency_key requeued",
        "category": "lexical",
        "relevances": {"queue/worker_pool.py::InMemoryDeadLetterQueue": 2, "queue/worker_pool.py::JobEnvelope": 1},
    },
    {
        "query_id": "lex_09",
        "query": "dijkstra_shortest_paths heapq",
        "category": "lexical",
        "relevances": {"algorithms/graph_search.py::dijkstra_shortest_paths": 2},
    },
    {
        "query_id": "lex_10",
        "query": "EarlyStoppingMonitor patience val_loss",
        "category": "lexical",
        "relevances": {"ml/training_loop.py::EarlyStoppingMonitor": 2},
    },
    # --- Semantic / conceptual paraphrase queries (where exact names aren't mentioned) ---
    {
        "query_id": "sem_01",
        "query": "prevent thundering herd when multiple requests miss cache simultaneously",
        "category": "semantic",
        "relevances": {"cache/lru_ttl.py::SingleFlightCoalescer": 2, "docs/api_security.md::Protecting Downstream Services": 1},
    },
    {
        "query_id": "sem_02",
        "query": "evict least recently used item in constant O(1) time with expiration",
        "category": "semantic",
        "relevances": {"cache/lru_ttl.py::LRUCacheO1": 2},
    },
    {
        "query_id": "sem_03",
        "query": "stop sending traffic and fail fast when an external service keeps failing",
        "category": "semantic",
        "relevances": {"resilience/circuit_breaker.py::CircuitBreaker": 2, "docs/api_security.md::Protecting Downstream Services": 1},
    },
    {
        "query_id": "sem_04",
        "query": "avoid synchronized retry storms using randomized wait intervals",
        "category": "semantic",
        "relevances": {"resilience/circuit_breaker.py::retry_with_exponential_backoff": 2},
    },
    {
        "query_id": "sem_05",
        "query": "prevent timing attacks when checking cryptographic signature equality",
        "category": "semantic",
        "relevances": {"docs/api_security.md::Preventing Timing Side Channels": 2, "auth/webhooks.py::verify_webhook_signature": 2, "auth/jwt_tokens.py::verify_jwt_hs256": 1},
    },
    {
        "query_id": "sem_06",
        "query": "paginate large SQL tables without slow OFFSET queries",
        "category": "semantic",
        "relevances": {"storage/connection_pool.py::encode_keyset_cursor": 2, "storage/connection_pool.py::decode_keyset_cursor": 2},
    },
    {
        "query_id": "sem_07",
        "query": "revert UI state automatically if the server mutation request fails",
        "category": "semantic",
        "relevances": {"frontend/optimisticUpdate.ts::applyOptimisticMutation": 2},
    },
    {
        "query_id": "sem_08",
        "query": "cancel outdated network requests while user is typing in search bar",
        "category": "semantic",
        "relevances": {"frontend/useDebouncedSearch.ts::useDebouncedSearch": 2},
    },
    {
        "query_id": "sem_09",
        "query": "combine sparse keyword rankings with vector search without score calibration",
        "category": "semantic",
        "relevances": {"ml/evaluation_metrics.py::compute_reciprocal_rank_fusion": 2, "docs/retrieval_architecture.md::Reciprocal Rank Fusion": 2},
    },
    {
        "query_id": "sem_10",
        "query": "break camelCase and snake_case variable names into searchable words",
        "category": "semantic",
        "relevances": {"algorithms/text_indexing.py::split_identifier_subtokens": 2},
    },
    {
        "query_id": "sem_11",
        "query": "measure classifier quality on heavily imbalanced fraud labels",
        "category": "semantic",
        "relevances": {"ml/evaluation_metrics.py::compute_pr_auc": 2},
    },
    {
        "query_id": "sem_12",
        "query": "route failed background tasks after max retries into storage for inspection",
        "category": "semantic",
        "relevances": {"queue/worker_pool.py::InMemoryDeadLetterQueue": 2},
    },
    # --- Disambiguation queries (lookalike symbols where Cross-Encoder shines) ---
    {
        "query_id": "dis_01",
        "query": "smooth bursty traffic using continuous token replenishment rather than fixed request window",
        "category": "disambiguation",
        "relevances": {"resilience/rate_limiter.py::TokenBucketLimiter": 2},
    },
    {
        "query_id": "dis_02",
        "query": "reject old webhook payloads beyond 5 minutes replay window",
        "category": "disambiguation",
        "relevances": {"auth/webhooks.py::verify_webhook_signature": 2},
    },
    {
        "query_id": "dis_03",
        "query": "hash long-lived API secret before saving it to database",
        "category": "disambiguation",
        "relevances": {"auth/webhooks.py::hash_api_key": 2},
    },
    {
        "query_id": "dis_04",
        "query": "validate JWT expiration timestamp with clock skew leeway",
        "category": "disambiguation",
        "relevances": {"auth/jwt_tokens.py::verify_jwt_hs256": 2},
    },
    {
        "query_id": "dis_05",
        "query": "suggest top ranked autocomplete terms matching prefix",
        "category": "disambiguation",
        "relevances": {"algorithms/text_indexing.py::AutocompleteTrie": 2},
    },
    {
        "query_id": "dis_06",
        "query": "schedule tasks in build order and detect circular dependencies",
        "category": "disambiguation",
        "relevances": {"algorithms/graph_search.py::kahn_topological_sort": 2},
    },
    {
        "query_id": "dis_07",
        "query": "why use cross encoder after bi encoder retrieval",
        "category": "disambiguation",
        "relevances": {"docs/retrieval_architecture.md::Cross-Encoder Reranking": 2},
    },
    {
        "query_id": "dis_08",
        "query": "train linear classifier using mini batch gradient updates and L2 regularization",
        "category": "disambiguation",
        "relevances": {"ml/training_loop.py::train_logistic_regression_sgd": 2},
    },
    {
        "query_id": "lex_11",
        "query": "generate_pkce_pair code_verifier S256 code_challenge",
        "category": "lexical",
        "relevances": {"auth/oauth_pkce.py::generate_pkce_pair": 2},
    },
    {
        "query_id": "lex_12",
        "query": "Int8ScalarQuantizer dequantize signed int8",
        "category": "lexical",
        "relevances": {"ml/vector_quantization.py::Int8ScalarQuantizer": 2},
    },
    {
        "query_id": "sem_13",
        "query": "shrink embedding RAM footprint by compressing float32 vectors four times smaller",
        "category": "semantic",
        "relevances": {"ml/vector_quantization.py::Int8ScalarQuantizer": 2},
    },
    {
        "query_id": "sem_14",
        "query": "check if an element was probably seen before using minimal bit memory",
        "category": "semantic",
        "relevances": {"algorithms/bloom_filter.py::BloomFilter": 2},
    },
    {
        "query_id": "sem_15",
        "query": "track dynamic connected components with path compression",
        "category": "semantic",
        "relevances": {"algorithms/disjoint_set.py::DisjointSetUnion": 2},
    },
    {
        "query_id": "sem_16",
        "query": "limit maximum concurrent requests per service pool without queuing",
        "category": "semantic",
        "relevances": {"resilience/bulkhead.py::BulkheadSemaphore": 2},
    },
    {
        "query_id": "dis_09",
        "query": "ensure SQL database schema scripts cannot be tampered with after execution",
        "category": "disambiguation",
        "relevances": {"storage/migrations.py::apply_sql_migrations": 2},
    },
    {
        "query_id": "dis_10",
        "query": "browser fetch wrapper that aborts slow HTTP requests and retries 5xx responses",
        "category": "disambiguation",
        "relevances": {"frontend/retryFetch.ts::fetchWithTimeoutRetry": 2},
    },
]


def ensure_sample_corpus(data_dir: Path = DATA_DIR) -> tuple[Path, Path]:
    """Materialize sample repository files and eval_queries.json onto disk."""
    repo_dir = data_dir / "sample_repo"
    for rel_path, content in SAMPLE_FILES.items():
        target = repo_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    eval_path = data_dir / "eval_queries.json"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(EVAL_QUERIES, indent=2), encoding="utf-8")
    return repo_dir, eval_path


def load_eval_queries(eval_path: Path | None = None) -> list[EvalQuery]:
    """Load evaluation benchmark queries from disk."""
    path = eval_path or (DATA_DIR / "eval_queries.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalQuery(
            query_id=item["query_id"],
            query=item["query"],
            category=item["category"],
            relevances=item["relevances"],
        )
        for item in raw
    ]
