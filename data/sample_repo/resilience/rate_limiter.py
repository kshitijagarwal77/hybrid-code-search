"""Traffic shaping and API quota enforcement algorithms."""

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
