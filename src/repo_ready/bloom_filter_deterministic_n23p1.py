"""Deterministic in-memory Bloom filter using double SHA-256 hashing.

Sizing is exact: for ``n`` expected items and target false-positive rate ``p``
the bit array has ``m = ceil(-n * ln(p) / ln(2)**2)`` bits and uses
``k = max(1, round(m / n * ln(2)))`` hash functions.  Bit positions come from
Kirsch-Mitzenmacher double hashing, ``(h1 + i * h2) % m``, where ``h1`` is the
first 8 bytes of ``SHA-256(item)`` and ``h2`` the first 8 bytes of
``SHA-256(SHA-256(item))`` (forced odd).  Nothing is random, so the same
inputs always produce the same bits.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, List, Union

Item = Union[str, bytes]


class BloomFilterError(ValueError):
    """Raised for invalid Bloom filter parameters or items."""


def _check_int(value: object, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BloomFilterError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise BloomFilterError(f"{name} must be >= {minimum}, got {value}")


def _check_params(expected_items: int, false_positive_rate: float) -> None:
    _check_int(expected_items, "expected_items", 1)
    if isinstance(false_positive_rate, bool) or not isinstance(false_positive_rate, (int, float)):
        raise BloomFilterError("false_positive_rate must be a number")
    if not (0.0 < false_positive_rate < 1.0):  # also rejects NaN
        raise BloomFilterError("false_positive_rate must be strictly between 0 and 1")


def optimal_bit_count(expected_items: int, false_positive_rate: float) -> int:
    """Return the exact number of bits ``m`` for the given target."""
    _check_params(expected_items, false_positive_rate)
    bits = -expected_items * math.log(false_positive_rate) / (math.log(2) ** 2)
    return max(1, math.ceil(bits))


def optimal_hash_count(expected_items: int, bit_count: int) -> int:
    """Return the optimal number of hash functions ``k`` (at least 1)."""
    _check_int(expected_items, "expected_items", 1)
    _check_int(bit_count, "bit_count", 1)
    return max(1, round(bit_count / expected_items * math.log(2)))


def _to_bytes(item: Item) -> bytes:
    if isinstance(item, bytes):
        return item
    if isinstance(item, str):
        return item.encode("utf-8")
    raise BloomFilterError(f"item must be str or bytes, got {type(item).__name__}")


class BloomFilter:
    """Fixed-size Bloom filter with deterministic double SHA-256 hashing."""

    def __init__(self, expected_items: int, false_positive_rate: float = 0.01) -> None:
        _check_params(expected_items, false_positive_rate)
        self.expected_items = expected_items
        self.false_positive_rate = float(false_positive_rate)
        self.bit_count = optimal_bit_count(expected_items, false_positive_rate)
        self.hash_count = optimal_hash_count(expected_items, self.bit_count)
        self._bits = bytearray((self.bit_count + 7) // 8)
        self._added = 0

    def _indexes(self, item: Item) -> List[int]:
        data = _to_bytes(item)
        d1 = hashlib.sha256(data).digest()
        d2 = hashlib.sha256(d1).digest()
        h1 = int.from_bytes(d1[:8], "big")
        h2 = int.from_bytes(d2[:8], "big") | 1
        return [(h1 + i * h2) % self.bit_count for i in range(self.hash_count)]

    def add(self, item: Item) -> None:
        """Insert ``item`` (``str`` is UTF-8 encoded)."""
        for idx in self._indexes(item):
            self._bits[idx >> 3] |= 1 << (idx & 7)
        self._added += 1

    def update(self, items: Iterable[Item]) -> None:
        """Insert every item of ``items``."""
        for item in items:
            self.add(item)

    def might_contain(self, item: Item) -> bool:
        """False means definitely absent; True means probably present."""
        return all(self._bits[i >> 3] & (1 << (i & 7)) for i in self._indexes(item))

    __contains__ = might_contain

    @property
    def added_count(self) -> int:
        """Number of ``add`` calls made (duplicates included)."""
        return self._added

    def set_bit_count(self) -> int:
        """Number of bits currently set."""
        return sum(bin(b).count("1") for b in self._bits)

    def estimated_false_positive_rate(self) -> float:
        """Estimate ``(1 - exp(-k * n / m)) ** k`` for the items added so far."""
        k, m = self.hash_count, self.bit_count
        return (1.0 - math.exp(-k * self._added / m)) ** k

    def to_bytes(self) -> bytes:
        """Return the raw bit array."""
        return bytes(self._bits)
