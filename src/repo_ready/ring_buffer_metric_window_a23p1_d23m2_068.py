"""Fixed-capacity numeric ring buffer with exact min, max, mean and nearest-rank percentiles.

Values are stored as given (int or finite float). Statistics are computed exactly:
the mean uses ``fractions.Fraction`` arithmetic and is converted to ``float`` only
once at the end; percentiles use the nearest-rank method on a sorted snapshot.

When the buffer is full, pushing a new value evicts the oldest one.
"""

from __future__ import annotations

import math
from fractions import Fraction
from numbers import Real
from typing import Iterator, List, Optional, Union

Number = Union[int, float]


def _validate_value(value: object) -> Number:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"value must be int or float, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"value must be finite, got {value!r}")
    return value


class RingBuffer:
    """A fixed-capacity window of numeric samples.

    Args:
        capacity: maximum number of samples retained; must be an int >= 1.

    Raises:
        TypeError: if capacity is not an int (bools are rejected).
        ValueError: if capacity is less than 1.
    """

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError(f"capacity must be int, got {type(capacity).__name__}")
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self._capacity: int = capacity
        self._slots: List[Optional[Number]] = [None] * capacity
        self._start: int = 0  # index of the oldest sample
        self._size: int = 0

    @property
    def capacity(self) -> int:
        """Maximum number of retained samples."""
        return self._capacity

    def __len__(self) -> int:
        return self._size

    def is_full(self) -> bool:
        """Return True when the buffer holds ``capacity`` samples."""
        return self._size == self._capacity

    def push(self, value: Number) -> Optional[Number]:
        """Append a sample, evicting the oldest one when full.

        Returns:
            The evicted sample, or None if nothing was evicted.

        Raises:
            TypeError: if value is not an int or float (bools are rejected).
            ValueError: if value is a non-finite float (NaN or infinity).
        """
        value = _validate_value(value)
        if self._size < self._capacity:
            self._slots[(self._start + self._size) % self._capacity] = value
            self._size += 1
            return None
        evicted = self._slots[self._start]
        self._slots[self._start] = value
        self._start = (self._start + 1) % self._capacity
        return evicted

    def values(self) -> List[Number]:
        """Return the retained samples ordered oldest to newest."""
        return [self._slots[(self._start + i) % self._capacity] for i in range(self._size)]  # type: ignore[misc]

    def __iter__(self) -> Iterator[Number]:
        return iter(self.values())

    def _require_non_empty(self) -> None:
        if self._size == 0:
            raise ValueError("buffer is empty")

    def min(self) -> Number:
        """Return the smallest retained sample.

        Raises:
            ValueError: if the buffer is empty.
        """
        self._require_non_empty()
        return min(self.values())

    def max(self) -> Number:
        """Return the largest retained sample.

        Raises:
            ValueError: if the buffer is empty.
        """
        self._require_non_empty()
        return max(self.values())

    def mean(self) -> float:
        """Return the arithmetic mean, computed exactly and rounded once to float.

        Raises:
            ValueError: if the buffer is empty.
        """
        self._require_non_empty()
        total = sum((Fraction(v) for v in self.values()), Fraction(0))
        return float(total / self._size)

    def percentile(self, p: Real) -> Number:
        """Return the nearest-rank percentile of the retained samples.

        With n samples sorted ascending, the result is the sample at 1-based rank
        ``max(1, ceil(p * n / 100))``. ``p = 0`` therefore yields the minimum and
        ``p = 100`` the maximum.

        Args:
            p: percentile in the closed range [0, 100].

        Raises:
            TypeError: if p is not a real number (bools are rejected).
            ValueError: if p is NaN, infinite, outside [0, 100], or the buffer is empty.
        """
        if isinstance(p, bool) or not isinstance(p, Real):
            raise TypeError(f"p must be a real number, got {type(p).__name__}")
        if isinstance(p, float) and not math.isfinite(p):
            raise ValueError(f"p must be finite, got {p!r}")
        if not 0 <= p <= 100:
            raise ValueError(f"p must be within [0, 100], got {p!r}")
        self._require_non_empty()
        ordered = sorted(self.values())
        n = len(ordered)
        rank = math.ceil(Fraction(p) * n / 100)
        rank = max(1, rank)
        return ordered[rank - 1]
