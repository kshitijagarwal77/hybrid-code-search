"""Concurrency isolation bulkheads and bounded timeout execution."""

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
