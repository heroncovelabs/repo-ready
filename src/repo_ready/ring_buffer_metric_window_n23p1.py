"""Fixed-capacity numeric ring buffer with exact window statistics.

Pure standard library.  :class:`MetricWindow` keeps the most recent ``capacity``
numeric samples.  Pushing into a full window evicts the oldest sample.

Statistics are exact:

- :meth:`MetricWindow.min` and :meth:`MetricWindow.max` return the stored sample.
- :meth:`MetricWindow.mean` returns a :class:`fractions.Fraction` (no rounding).
- :meth:`MetricWindow.percentile` uses the nearest-rank method: for ``p`` in
  ``[0, 100]`` the result is the sample at 1-based rank ``ceil(p * n / 100)`` of
  the sorted window, where rank 0 is treated as rank 1.

Samples must be ``int`` or ``float`` (not ``bool``) and finite.  Floats are
converted to exact fractions; percentile arguments given as floats are read via
their shortest decimal representation so that e.g. ``99.9`` means exactly 99.9.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction

__all__ = ["MetricWindow"]

Number = int | float


def _validate_sample(value: object) -> Number:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"sample must be an int or float, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"sample must be finite, got {value!r}")
    return value


def _validate_percentile(p: object) -> Fraction:
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise TypeError(f"percentile must be an int or float, got {p!r}")
    if isinstance(p, float) and not math.isfinite(p):
        raise ValueError(f"percentile must be finite, got {p!r}")
    value = Fraction(str(p)) if isinstance(p, float) else Fraction(p)
    if value < 0 or value > 100:
        raise ValueError(f"percentile must be within [0, 100], got {p!r}")
    return value


class MetricWindow:
    """A ring buffer holding the last ``capacity`` numeric samples."""

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError(f"capacity must be an int, got {capacity!r}")
        if capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity}")
        self._capacity = capacity
        self._slots: list[Number | None] = [None] * capacity
        self._start = 0
        self._size = 0

    @property
    def capacity(self) -> int:
        """Maximum number of samples held at once."""
        return self._capacity

    def __len__(self) -> int:
        return self._size

    def is_full(self) -> bool:
        """Return ``True`` when the window holds ``capacity`` samples."""
        return self._size == self._capacity

    def push(self, value: Number) -> Number | None:
        """Add ``value``, evicting and returning the oldest sample if full.

        Returns ``None`` when nothing was evicted.
        """
        sample = _validate_sample(value)
        if self._size < self._capacity:
            self._slots[(self._start + self._size) % self._capacity] = sample
            self._size += 1
            return None
        evicted = self._slots[self._start]
        self._slots[self._start] = sample
        self._start = (self._start + 1) % self._capacity
        return evicted

    def extend(self, values: Iterable[Number]) -> None:
        """Push each of ``values`` in order."""
        for value in values:
            self.push(value)

    def clear(self) -> None:
        """Remove every sample; capacity is unchanged."""
        self._slots = [None] * self._capacity
        self._start = 0
        self._size = 0

    def values(self) -> list[Number]:
        """Return the samples oldest first."""
        return [
            self._slots[(self._start + i) % self._capacity]  # type: ignore[misc]
            for i in range(self._size)
        ]

    def _require_samples(self) -> list[Number]:
        if self._size == 0:
            raise ValueError("window is empty")
        return self.values()

    def min(self) -> Number:
        """Return the smallest sample; raises ``ValueError`` when empty."""
        return min(self._require_samples())

    def max(self) -> Number:
        """Return the largest sample; raises ``ValueError`` when empty."""
        return max(self._require_samples())

    def mean(self) -> Fraction:
        """Return the exact arithmetic mean; raises ``ValueError`` when empty."""
        samples = self._require_samples()
        total = sum(Fraction(v) for v in samples)
        return total / len(samples)

    def percentile(self, p: Number) -> Number:
        """Return the nearest-rank ``p``-th percentile of the window.

        ``p`` must be within ``[0, 100]``; raises ``ValueError`` when the window
        is empty or ``p`` is out of range.
        """
        fraction = _validate_percentile(p)
        samples = sorted(self._require_samples())
        n = len(samples)
        rank = math.ceil(fraction * n / 100)
        return samples[max(rank, 1) - 1]
