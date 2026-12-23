"""Deterministic in-memory Bloom filter.

Sizing follows the standard formulas for a capacity ``n`` and a target
false-positive rate ``p``:

- ``m = ceil(-n * ln(p) / ln(2) ** 2)`` bits;
- ``k = max(1, round(m / n * ln(2)))`` hash positions per item.

Positions come from double hashing over ``SHA-256(SHA-256(item))``: the two
16-byte halves of the digest are read as big-endian integers ``h1`` and ``h2``,
and position ``i`` is ``(h1 + i * step) mod m``, where ``step`` is ``h2 mod m``
(or ``1`` when that is zero, so the positions do not all collapse into one).

Nothing is seeded or randomised, so the same parameters and items give the same
bit array on every run and platform. Text is encoded as UTF-8, so a ``str`` and
its UTF-8 ``bytes`` are the same item.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable


def _require_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")


def optimal_parameters(capacity: int, error_rate: float) -> tuple[int, int]:
    """Return ``(size_bits, num_hashes)`` for a capacity and target error rate."""
    _require_positive_int("capacity", capacity)
    if not 0.0 < error_rate < 1.0:
        raise ValueError("error_rate must be between 0 and 1, exclusive")
    size_bits = math.ceil(-capacity * math.log(error_rate) / math.log(2) ** 2)
    num_hashes = max(1, round(size_bits / capacity * math.log(2)))
    return size_bits, num_hashes


class BloomFilter:
    """Set membership with possible false positives and no false negatives."""

    def __init__(self, size_bits: int, num_hashes: int) -> None:
        _require_positive_int("size_bits", size_bits)
        _require_positive_int("num_hashes", num_hashes)
        self._size_bits = size_bits
        self._num_hashes = num_hashes
        self._bits = bytearray((size_bits + 7) // 8)
        self._count = 0

    @classmethod
    def from_capacity(cls, capacity: int, error_rate: float) -> BloomFilter:
        """Build a filter sized for ``capacity`` items at ``error_rate``."""
        return cls(*optimal_parameters(capacity, error_rate))

    @property
    def size_bits(self) -> int:
        """Exact number of addressable bits (``m``)."""
        return self._size_bits

    @property
    def num_hashes(self) -> int:
        """Number of positions per item (``k``)."""
        return self._num_hashes

    @property
    def count(self) -> int:
        """Number of insertions, including repeated items."""
        return self._count

    @property
    def bits_set(self) -> int:
        """Number of bits currently set to one."""
        return int.from_bytes(self._bits, "little").bit_count()

    def to_bytes(self) -> bytes:
        """Return the bit array; bit ``j`` is bit ``j % 8`` of byte ``j // 8``."""
        return bytes(self._bits)

    def positions(self, item: str | bytes) -> tuple[int, ...]:
        """Return the ``num_hashes`` bit positions for ``item``."""
        if isinstance(item, str):
            data = item.encode("utf-8")
        elif isinstance(item, bytes):
            data = item
        else:
            raise TypeError("item must be str or bytes")
        digest = hashlib.sha256(hashlib.sha256(data).digest()).digest()
        first = int.from_bytes(digest[:16], "big")
        step = int.from_bytes(digest[16:], "big") % self._size_bits or 1
        return tuple(
            (first + index * step) % self._size_bits
            for index in range(self._num_hashes)
        )

    def add(self, item: str | bytes) -> None:
        """Insert ``item``."""
        for position in self.positions(item):
            self._bits[position // 8] |= 1 << (position % 8)
        self._count += 1

    def update(self, items: Iterable[str | bytes]) -> None:
        """Insert every item in order."""
        for item in items:
            self.add(item)

    def __contains__(self, item: str | bytes) -> bool:
        return all(
            self._bits[position // 8] & (1 << (position % 8))
            for position in self.positions(item)
        )

    def estimated_false_positive_rate(self) -> float:
        """Return ``(1 - exp(-k * count / m)) ** k``.

        This is the textbook estimate for distinct insertions. Repeated items
        are counted each time, which makes the estimate higher than needed.
        """
        exponent = -self._num_hashes * self._count / self._size_bits
        return (-math.expm1(exponent)) ** self._num_hashes
