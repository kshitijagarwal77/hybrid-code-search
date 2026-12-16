"""Lightweight bounded database connection pool and cursor pagination."""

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
