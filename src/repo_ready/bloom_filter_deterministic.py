"""Deterministic in-memory Bloom filter built on double SHA-256 hashing.

Bit positions are derived with the Kirsch-Mitzenmacher scheme
``index_i = (h1 + i * h2) mod m`` where ``h1`` is the SHA-256 digest of the
item and ``h2`` is the SHA-256 digest of that digest (double SHA-256), both
read as big-endian integers.  No randomness or process-salted ``hash()`` is
involved, so the same items always set the same bits on every platform.

The bit array holds exactly ``bit_count`` bits, packed into
``ceil(bit_count / 8)`` bytes with any padding bits in the last byte kept
zero.  :func:`optimal_bit_count` and :func:`optimal_hash_count` size a filter
for a target capacity and false-positive rate, and
:func:`estimate_false_positive_rate` gives ``(1 - e^(-k*n/m))^k``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable

Item = str | bytes | bytearray | memoryview


class BloomFilterError(ValueError):
    """Raised for invalid Bloom filter parameters or items."""


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BloomFilterError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise BloomFilterError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_rate(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BloomFilterError(
            f"false_positive_rate must be a number, got {type(value).__name__}"
        )
    rate = float(value)
    if not 0.0 < rate < 1.0:
        raise BloomFilterError(
            f"false_positive_rate must be strictly between 0 and 1, got {value}"
        )
    return rate


def _item_bytes(item: object) -> bytes:
    if isinstance(item, str):
        return item.encode("utf-8")
    if isinstance(item, (bytes, bytearray, memoryview)):
        return bytes(item)
    raise BloomFilterError(f"item must be str or bytes-like, got {type(item).__name__}")


def optimal_bit_count(capacity: int, false_positive_rate: float) -> int:
    """Return ``ceil(-n * ln(p) / ln(2)^2)``, the bits needed for ``n`` items."""
    n = _require_int("capacity", capacity, 1)
    p = _require_rate(false_positive_rate)
    return max(1, math.ceil(-n * math.log(p) / (math.log(2) ** 2)))


def optimal_hash_count(bit_count: int, capacity: int) -> int:
    """Return ``round(m / n * ln(2))`` hash functions, never fewer than one."""
    m = _require_int("bit_count", bit_count, 1)
    n = _require_int("capacity", capacity, 1)
    return max(1, round(m / n * math.log(2)))


def estimate_false_positive_rate(bit_count: int, hash_count: int, item_count: int) -> float:
    """Return the expected false-positive rate ``(1 - e^(-k*n/m))^k``."""
    m = _require_int("bit_count", bit_count, 1)
    k = _require_int("hash_count", hash_count, 1)
    n = _require_int("item_count", item_count, 0)
    return (1.0 - math.exp(-k * n / m)) ** k


def bit_indexes(item: Item, bit_count: int, hash_count: int) -> tuple[int, ...]:
    """Return the ``hash_count`` bit positions for ``item`` in an ``m``-bit array."""
    data = _item_bytes(item)
    m = _require_int("bit_count", bit_count, 1)
    k = _require_int("hash_count", hash_count, 1)
    first = hashlib.sha256(data).digest()
    second = hashlib.sha256(first).digest()
    h1 = int.from_bytes(first, "big")
    h2 = int.from_bytes(second, "big")
    return tuple((h1 + i * h2) % m for i in range(k))


class BloomFilter:
    """Fixed-size Bloom filter with exactly ``bit_count`` bits."""

    def __init__(self, bit_count: int, hash_count: int) -> None:
        self._bit_count = _require_int("bit_count", bit_count, 1)
        self._hash_count = _require_int("hash_count", hash_count, 1)
        self._bits = bytearray((self._bit_count + 7) // 8)
        self._item_count = 0

    @classmethod
    def for_capacity(cls, capacity: int, false_positive_rate: float) -> BloomFilter:
        """Build a filter sized for ``capacity`` items at ``false_positive_rate``."""
        bit_count = optimal_bit_count(capacity, false_positive_rate)
        return cls(bit_count, optimal_hash_count(bit_count, capacity))

    @property
    def bit_count(self) -> int:
        return self._bit_count

    @property
    def hash_count(self) -> int:
        return self._hash_count

    @property
    def item_count(self) -> int:
        """Number of :meth:`add` calls, including repeated items."""
        return self._item_count

    def add(self, item: Item) -> None:
        for index in bit_indexes(item, self._bit_count, self._hash_count):
            self._bits[index >> 3] |= 1 << (index & 7)
        self._item_count += 1

    def update(self, items: Iterable[Item]) -> None:
        for item in items:
            self.add(item)

    def might_contain(self, item: Item) -> bool:
        """Return ``False`` if ``item`` was never added; ``True`` if it may have been."""
        return all(
            self._bits[index >> 3] & (1 << (index & 7))
            for index in bit_indexes(item, self._bit_count, self._hash_count)
        )

    def __contains__(self, item: object) -> bool:
        return self.might_contain(item)  # type: ignore[arg-type]

    def bits_set(self) -> int:
        """Return how many of the ``bit_count`` bits are set."""
        return sum(bin(byte).count("1") for byte in self._bits)

    def false_positive_rate(self) -> float:
        """Estimate the current false-positive rate from :attr:`item_count`."""
        return estimate_false_positive_rate(
            self._bit_count, self._hash_count, self._item_count
        )

    def to_bytes(self) -> bytes:
        """Return the packed bit array (bit ``i`` is bit ``i % 8`` of byte ``i // 8``)."""
        return bytes(self._bits)
