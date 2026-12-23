"""Deterministic in-memory Bloom filter using double SHA-256 hashing.

Bit positions are ``(h1 + i * h2) mod m`` where ``h1 = SHA-256(item)`` and
``h2 = SHA-256(h1 digest)`` (forced odd), both read as big-endian integers.
The bit array is exactly ``ceil(m / 8)`` bytes for ``m`` bits.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable

_LN2 = math.log(2.0)


class BloomFilterError(ValueError):
    """Raised for invalid Bloom filter parameters or items."""


def _check_int(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BloomFilterError(f"{name} must be an int")
    if value < minimum:
        raise BloomFilterError(f"{name} must be >= {minimum}")
    return value


def optimal_num_bits(expected_items: int, false_positive_rate: float) -> int:
    """Exact bit count: ceil(-n * ln(p) / (ln 2)^2)."""
    n = _check_int("expected_items", expected_items)
    if isinstance(false_positive_rate, bool) or not isinstance(
        false_positive_rate, (int, float)
    ):
        raise BloomFilterError("false_positive_rate must be a number")
    p = float(false_positive_rate)
    if not (0.0 < p < 1.0):
        raise BloomFilterError("false_positive_rate must be in (0, 1)")
    return max(1, math.ceil(-n * math.log(p) / (_LN2 * _LN2)))


def optimal_num_hashes(expected_items: int, num_bits: int) -> int:
    """Hash count: max(1, round(m / n * ln 2))."""
    n = _check_int("expected_items", expected_items)
    m = _check_int("num_bits", num_bits)
    return max(1, round(m / n * _LN2))


def _to_bytes(item: str | bytes) -> bytes:
    if isinstance(item, bytes):
        return item
    if isinstance(item, str):
        return item.encode("utf-8")
    raise BloomFilterError("item must be str or bytes")


class BloomFilter:
    """Fixed-size Bloom filter with deterministic hashing."""

    def __init__(self, num_bits: int, num_hashes: int) -> None:
        self._m = _check_int("num_bits", num_bits)
        self._k = _check_int("num_hashes", num_hashes)
        self._bits = bytearray((self._m + 7) // 8)
        self._count = 0

    @classmethod
    def from_capacity(
        cls, expected_items: int, false_positive_rate: float
    ) -> BloomFilter:
        m = optimal_num_bits(expected_items, false_positive_rate)
        return cls(m, optimal_num_hashes(expected_items, m))

    @property
    def num_bits(self) -> int:
        return self._m

    @property
    def num_hashes(self) -> int:
        return self._k

    @property
    def num_bytes(self) -> int:
        return len(self._bits)

    @property
    def count(self) -> int:
        """Number of add() calls (duplicates included)."""
        return self._count

    def __len__(self) -> int:
        return self._count

    def positions(self, item: str | bytes) -> tuple[int, ...]:
        """Bit indices for ``item`` (may contain repeats)."""
        data = _to_bytes(item)
        d1 = hashlib.sha256(data).digest()
        d2 = hashlib.sha256(d1).digest()
        h1 = int.from_bytes(d1, "big")
        h2 = int.from_bytes(d2, "big") | 1
        return tuple((h1 + i * h2) % self._m for i in range(self._k))

    def add(self, item: str | bytes) -> None:
        for pos in self.positions(item):
            self._bits[pos >> 3] |= 1 << (pos & 7)
        self._count += 1

    def update(self, items: Iterable[str | bytes]) -> None:
        if isinstance(items, (str, bytes)):
            raise BloomFilterError("items must be an iterable of str or bytes")
        for item in items:
            self.add(item)

    def might_contain(self, item: str | bytes) -> bool:
        return all(
            self._bits[pos >> 3] & (1 << (pos & 7)) for pos in self.positions(item)
        )

    def __contains__(self, item: object) -> bool:
        if not isinstance(item, (str, bytes)):
            raise BloomFilterError("item must be str or bytes")
        return self.might_contain(item)

    def set_bit_count(self) -> int:
        return sum(bin(b).count("1") for b in self._bits)

    def estimated_false_positive_rate(self, items: int | None = None) -> float:
        """(1 - exp(-k n / m)) ** k for n inserted items (default: count)."""
        n = self._count if items is None else _check_int("items", items, 0)
        return (1.0 - math.exp(-self._k * n / self._m)) ** self._k

    def to_bytes(self) -> bytes:
        return bytes(self._bits)
