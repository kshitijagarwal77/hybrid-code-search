"""Fault-tolerance primitives for unstable downstream RPCs."""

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
