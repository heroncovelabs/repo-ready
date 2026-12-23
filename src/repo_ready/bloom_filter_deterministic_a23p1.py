"""Deterministic in-memory Bloom filter built on SHA-256 double hashing.

The bit array is sized exactly from the expected capacity and target
false-positive rate using the standard formulas::

    m = ceil(-n * ln(p) / ln(2) ** 2)
    k = max(1, round(m / n * ln(2)))

Bit positions use Kirsch-Mitzenmacher double hashing.  ``h1`` is taken from
``SHA-256(item)`` and ``h2`` from ``SHA-256(SHA-256(item))``; the ``i``-th
position is ``(h1 + i * h2) mod m``.  No process-level randomness (such as
Python's salted ``hash``) is involved, so the same items always set the same
bits across runs and platforms.

Items may be ``str`` (encoded as UTF-8) or ``bytes``.  Invalid arguments
raise ``TypeError`` or ``ValueError`` with an explicit message.
"""

from __future__ import annotations

import hashlib
import math

_LN2 = math.log(2)


def _require_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _require_non_negative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _require_probability(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float")
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1")
    return float(value)


def _item_bytes(item: object) -> bytes:
    if isinstance(item, str):
        return item.encode("utf-8")
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    raise TypeError("item must be str or bytes")


def optimal_bit_count(capacity: int, false_positive_rate: float) -> int:
    """Return the exact number of bits for ``capacity`` items at ``false_positive_rate``."""
    n = _require_positive_int("capacity", capacity)
    p = _require_probability("false_positive_rate", false_positive_rate)
    return math.ceil(-n * math.log(p) / (_LN2 * _LN2))


def optimal_hash_count(bit_count: int, capacity: int) -> int:
    """Return the number of hash functions minimising false positives."""
    m = _require_positive_int("bit_count", bit_count)
    n = _require_positive_int("capacity", capacity)
    return max(1, round(m / n * _LN2))


def estimate_false_positive_rate(bit_count: int, hash_count: int, item_count: int) -> float:
    """Return the expected false-positive rate ``(1 - e^(-k*n/m))^k``."""
    m = _require_positive_int("bit_count", bit_count)
    k = _require_positive_int("hash_count", hash_count)
    n = _require_non_negative_int("item_count", item_count)
    return (1.0 - math.exp(-k * n / m)) ** k


def hash_positions(item: str | bytes, bit_count: int, hash_count: int) -> list[int]:
    """Return the ``hash_count`` bit positions for ``item`` in an ``m``-bit array."""
    data = _item_bytes(item)
    m = _require_positive_int("bit_count", bit_count)
    k = _require_positive_int("hash_count", hash_count)
    first = hashlib.sha256(data).digest()
    second = hashlib.sha256(first).digest()
    h1 = int.from_bytes(first[:8], "big")
    h2 = int.from_bytes(second[:8], "big")
    return [(h1 + i * h2) % m for i in range(k)]


class BloomFilter:
    """Fixed-size Bloom filter with deterministic SHA-256 double hashing."""

    def __init__(self, capacity: int, false_positive_rate: float) -> None:
        self._capacity = _require_positive_int("capacity", capacity)
        self._target_rate = _require_probability("false_positive_rate", false_positive_rate)
        self._bit_count = optimal_bit_count(self._capacity, self._target_rate)
        self._hash_count = optimal_hash_count(self._bit_count, self._capacity)
        self._bits = bytearray((self._bit_count + 7) // 8)
        self._item_count = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def target_false_positive_rate(self) -> float:
        return self._target_rate

    @property
    def bit_count(self) -> int:
        return self._bit_count

    @property
    def hash_count(self) -> int:
        return self._hash_count

    @property
    def item_count(self) -> int:
        """Number of ``add`` calls that set at least one new bit."""
        return self._item_count

    def _get_bit(self, index: int) -> bool:
        return bool(self._bits[index >> 3] & (1 << (index & 7)))

    def add(self, item: str | bytes) -> bool:
        """Insert ``item``; return ``True`` if it was not already (probably) present."""
        changed = False
        for index in hash_positions(item, self._bit_count, self._hash_count):
            mask = 1 << (index & 7)
            if not self._bits[index >> 3] & mask:
                self._bits[index >> 3] |= mask
                changed = True
        if changed:
            self._item_count += 1
        return changed

    def might_contain(self, item: str | bytes) -> bool:
        """Return ``False`` if ``item`` is definitely absent, ``True`` if possibly present."""
        return all(
            self._get_bit(index)
            for index in hash_positions(item, self._bit_count, self._hash_count)
        )

    def __contains__(self, item: object) -> bool:
        return self.might_contain(item)  # type: ignore[arg-type]

    def __len__(self) -> int:
        return self._item_count

    def set_bit_count(self) -> int:
        """Return the number of bits currently set to one."""
        return sum(bin(byte).count("1") for byte in self._bits)

    def estimated_false_positive_rate(self) -> float:
        """Return the expected false-positive rate for the current item count."""
        return estimate_false_positive_rate(self._bit_count, self._hash_count, self._item_count)

    def to_hex(self) -> str:
        """Return the bit array as lowercase hex (bit ``i`` is bit ``i % 8`` of byte ``i // 8``)."""
        return self._bits.hex()
