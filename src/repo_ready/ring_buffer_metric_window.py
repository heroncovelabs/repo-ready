"""Fixed-capacity numeric ring buffer with exact window statistics.

:class:`RingBufferMetricWindow` keeps the most recent ``capacity`` samples.
Once full, each new sample overwrites the oldest one.  Statistics are computed
over the samples currently in the window:

* ``min`` and ``max`` return the stored sample unchanged.
* ``mean`` sums the samples as exact rationals (:class:`fractions.Fraction`)
  and rounds once, so the result is the correctly rounded true mean and does
  not depend on insertion order.
* ``percentile`` uses the nearest-rank method: for ``0 < p <= 100`` it returns
  the sample at 1-based rank ``ceil(p / 100 * n)`` in ascending order, and for
  ``p == 0`` the minimum.  The rank is computed with exact arithmetic, so it
  never suffers from floating-point drift.

Samples must be finite ``int`` or ``float`` values; ``bool`` is rejected.
Invalid input raises ``TypeError`` or ``ValueError`` and leaves the window
unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction
from typing import Union

Number = Union[int, float]


def _check_number(value: object, name: str) -> Number:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


class RingBufferMetricWindow:
    """Sliding window over the last ``capacity`` numeric samples."""

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError(f"capacity must be an int, got {type(capacity).__name__}")
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._capacity = capacity
        self._slots: list[Number] = []
        self._head = 0  # index of the oldest sample once the buffer is full

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return len(self._slots)

    def is_full(self) -> bool:
        return len(self._slots) == self._capacity

    def push(self, value: Number) -> Number | None:
        """Add ``value`` and return the evicted oldest sample, if any."""
        sample = _check_number(value, "value")
        if not self.is_full():
            self._slots.append(sample)
            return None
        evicted = self._slots[self._head]
        self._slots[self._head] = sample
        self._head = (self._head + 1) % self._capacity
        return evicted

    def extend(self, values: Iterable[Number]) -> None:
        """Push every value in order; nothing is added if any value is invalid."""
        samples = [_check_number(value, f"values[{index}]") for index, value in enumerate(values)]
        for sample in samples:
            self.push(sample)

    def clear(self) -> None:
        self._slots = []
        self._head = 0

    def values(self) -> list[Number]:
        """Return the samples in insertion order, oldest first."""
        return self._slots[self._head :] + self._slots[: self._head]

    def min(self) -> Number:
        return min(self._require_samples())

    def max(self) -> Number:
        return max(self._require_samples())

    def mean(self) -> float:
        samples = self._require_samples()
        total = sum((Fraction(sample) for sample in samples), Fraction(0))
        return float(total / len(samples))

    def percentile(self, p: Number) -> Number:
        """Return the nearest-rank ``p``-th percentile for ``0 <= p <= 100``."""
        rank_percent = _check_number(p, "p")
        if not 0 <= rank_percent <= 100:
            raise ValueError("p must be between 0 and 100")
        ordered = sorted(self._require_samples())
        rank = math.ceil(Fraction(rank_percent) * len(ordered) / 100)
        return ordered[max(rank, 1) - 1]

    def _require_samples(self) -> list[Number]:
        if not self._slots:
            raise ValueError("window is empty")
        return self._slots
