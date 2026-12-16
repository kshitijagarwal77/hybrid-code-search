"""Space-efficient probabilistic set membership filter."""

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
