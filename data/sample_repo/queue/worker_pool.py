"""Background task scheduling, dead-letter routing, and idempotency guards."""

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
