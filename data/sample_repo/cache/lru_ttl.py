"""O(1) in-memory caches with eviction, expiration, and stampede protection."""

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
