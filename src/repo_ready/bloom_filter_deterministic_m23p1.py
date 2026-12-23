"""Deterministic in-memory Bloom filter built on double SHA-256 hashing.

Bit positions use the Kirsch-Mitzenmacher double-hashing scheme
``g_i(x) = (h1(x) + i * h2(x)) mod m`` where ``h1`` is the integer value of
``SHA-256(x)`` and ``h2`` is the integer value of ``SHA-256(SHA-256(x))``.
No per-process salt or random seed is involved, so the same inserts always
produce byte-identical filters.

The bit array holds exactly ``num_bits`` bits: storage is rounded up to whole
bytes, but padding bits in the last byte are never set.  ``optimal_parameters``
derives the bit count and hash count for a target capacity and false-positive
rate, and ``BloomFilter.false_positive_rate`` estimates the current rate as
``(1 - exp(-k * n / m)) ** k``.  Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import math

__all__ = [
    "BloomFilter",
    "bit_positions",
    "estimate_false_positive_rate",
    "optimal_parameters",
]


def _require_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _require_non_negative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _require_probability(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"error_rate must be a float, got {type(value).__name__}")
    rate = float(value)
    if not 0.0 < rate < 1.0:
        raise ValueError(f"error_rate must be strictly between 0 and 1, got {value}")
    return rate


def _item_bytes(item: str | bytes) -> bytes:
    if isinstance(item, str):
        return item.encode("utf-8")
    if isinstance(item, bytes):
        return item
    raise TypeError(f"item must be str or bytes, got {type(item).__name__}")


def optimal_parameters(capacity: int, error_rate: float) -> tuple[int, int]:
    """Return ``(num_bits, num_hashes)`` for ``capacity`` items at ``error_rate``.

    Uses ``m = ceil(-n * ln(p) / ln(2) ** 2)`` and
    ``k = max(1, round(m / n * ln(2)))``.
    """
    n = _require_positive_int("capacity", capacity)
    p = _require_probability(error_rate)
    num_bits = math.ceil(-n * math.log(p) / (math.log(2) ** 2))
    num_hashes = max(1, round(num_bits / n * math.log(2)))
    return num_bits, num_hashes


def estimate_false_positive_rate(num_bits: int, num_hashes: int, num_items: int) -> float:
    """Return the expected false-positive rate ``(1 - exp(-k * n / m)) ** k``."""
    m = _require_positive_int("num_bits", num_bits)
    k = _require_positive_int("num_hashes", num_hashes)
    n = _require_non_negative_int("num_items", num_items)
    return (1.0 - math.exp(-k * n / m)) ** k


def bit_positions(item: str | bytes, num_bits: int, num_hashes: int) -> tuple[int, ...]:
    """Return the ``num_hashes`` bit indexes for ``item`` (str is UTF-8 encoded)."""
    data = _item_bytes(item)
    m = _require_positive_int("num_bits", num_bits)
    k = _require_positive_int("num_hashes", num_hashes)
    first = hashlib.sha256(data).digest()
    second = hashlib.sha256(first).digest()
    h1 = int.from_bytes(first, "big")
    h2 = int.from_bytes(second, "big")
    return tuple((h1 + i * h2) % m for i in range(k))


class BloomFilter:
    """Fixed-size Bloom filter with exactly ``num_bits`` bits and ``num_hashes`` probes."""

    def __init__(self, num_bits: int, num_hashes: int) -> None:
        self._num_bits = _require_positive_int("num_bits", num_bits)
        self._num_hashes = _require_positive_int("num_hashes", num_hashes)
        self._bits = bytearray((self._num_bits + 7) // 8)
        self._num_items = 0

    @classmethod
    def for_capacity(cls, capacity: int, error_rate: float) -> BloomFilter:
        """Build a filter sized by :func:`optimal_parameters`."""
        num_bits, num_hashes = optimal_parameters(capacity, error_rate)
        return cls(num_bits, num_hashes)

    @property
    def num_bits(self) -> int:
        return self._num_bits

    @property
    def num_hashes(self) -> int:
        return self._num_hashes

    @property
    def num_items(self) -> int:
        """Number of ``add`` calls made, including repeated items."""
        return self._num_items

    def add(self, item: str | bytes) -> None:
        for position in bit_positions(item, self._num_bits, self._num_hashes):
            self._bits[position >> 3] |= 1 << (position & 7)
        self._num_items += 1

    def might_contain(self, item: str | bytes) -> bool:
        """Return False if ``item`` was definitely never added, True otherwise."""
        return all(
            self._bits[position >> 3] & (1 << (position & 7))
            for position in bit_positions(item, self._num_bits, self._num_hashes)
        )

    def __contains__(self, item: object) -> bool:
        return self.might_contain(item)  # type: ignore[arg-type]

    def bit_count(self) -> int:
        """Return the number of set bits."""
        return sum(byte.bit_count() for byte in self._bits)

    def false_positive_rate(self) -> float:
        """Estimate the current false-positive rate from the number of adds."""
        return estimate_false_positive_rate(self._num_bits, self._num_hashes, self._num_items)

    def to_bytes(self) -> bytes:
        """Return the bit array; bit ``i`` is bit ``i % 8`` of byte ``i // 8``."""
        return bytes(self._bits)
