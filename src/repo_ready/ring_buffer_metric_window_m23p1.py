"""Fixed-capacity ring buffer with exact window statistics.

``RingBufferMetricWindow`` keeps the most recent ``capacity`` numeric samples
and reports their min, max, mean and nearest-rank percentiles::

    window = RingBufferMetricWindow(3)
    window.extend([5, 1, 4, 2])  # 5 is evicted
    window.values()              # (1, 4, 2)
    window.percentile(50)        # 2

Samples are finite ``int`` or ``float`` values (``bool`` is rejected).  All
statistics are computed from the samples currently held, with no running
totals, so evicted values never leave floating-point drift behind.  Error
messages do not echo input values.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction


class RingBufferMetricWindow:
    """Sliding window over the latest ``capacity`` numeric samples."""

    def __init__(self, capacity: int) -> None:
        """Create an empty window.

        Raises ``TypeError`` if ``capacity`` is not an integer and
        ``ValueError`` if it is less than 1.
        """
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("capacity must be an integer")
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._capacity = capacity
        self._buffer: list[int | float] = []
        self._oldest = 0

    @property
    def capacity(self) -> int:
        """Maximum number of samples held."""
        return self._capacity

    def __len__(self) -> int:
        return len(self._buffer)

    def add(self, value: int | float) -> None:
        """Append ``value``, evicting the oldest sample when the window is full.

        Raises ``TypeError`` if ``value`` is not an ``int`` or ``float`` and
        ``ValueError`` if it is NaN or infinite.
        """
        self._push(_validate_sample(value))

    def extend(self, values: Iterable[int | float]) -> None:
        """Append every item of ``values`` in order.

        All items are validated before any is added, so the window is unchanged
        if this raises.  Errors are the same as for :meth:`add`; a non-iterable
        ``values`` raises ``TypeError``.
        """
        samples = [_validate_sample(value) for value in values]
        for sample in samples:
            self._push(sample)

    def values(self) -> tuple[int | float, ...]:
        """Return the held samples from oldest to newest."""
        return tuple(self._buffer[self._oldest :] + self._buffer[: self._oldest])

    def min(self) -> int | float:
        """Return the smallest held sample; ``ValueError`` if empty."""
        self._require_samples()
        return min(self.values())

    def max(self) -> int | float:
        """Return the largest held sample; ``ValueError`` if empty."""
        self._require_samples()
        return max(self.values())

    def mean(self) -> float:
        """Return the exact arithmetic mean, rounded once to a ``float``.

        Raises ``ValueError`` if the window is empty and ``OverflowError`` if
        the mean of very large integers does not fit in a ``float``.
        """
        self._require_samples()
        total = sum((Fraction(value) for value in self._buffer), Fraction(0))
        return float(total / len(self._buffer))

    def percentile(self, percent: int | float) -> int | float:
        """Return the nearest-rank percentile of the held samples.

        The result is the sample at 1-based rank ``ceil(percent / 100 * n)`` in
        ascending order, with ``percent=0`` giving the minimum.  A float
        ``percent`` is read as its shortest decimal form (``99.9`` means
        exactly 999/1000), so binary rounding cannot shift the rank.

        Raises ``TypeError`` if ``percent`` is not an ``int`` or ``float``, and
        ``ValueError`` if it is outside ``[0, 100]`` or the window is empty.
        """
        if isinstance(percent, bool) or not isinstance(percent, (int, float)):
            raise TypeError("percent must be an int or float")
        # NaN fails both comparisons, so it is rejected here as well.
        if not 0 <= percent <= 100:
            raise ValueError("percent must be between 0 and 100")
        self._require_samples()
        exact = (
            Fraction(repr(float(percent)))
            if isinstance(percent, float)
            else Fraction(percent)
        )
        rank = max(1, math.ceil(exact * len(self._buffer) / 100))
        return sorted(self.values())[rank - 1]

    def _push(self, sample: int | float) -> None:
        if len(self._buffer) < self._capacity:
            self._buffer.append(sample)
            return
        self._buffer[self._oldest] = sample
        self._oldest = (self._oldest + 1) % self._capacity

    def _require_samples(self) -> None:
        if not self._buffer:
            raise ValueError("window is empty")


def _validate_sample(value: object) -> int | float:
    """Return ``value`` if it is a finite real sample, else raise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("sample must be an int or float")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("sample must be finite")
    return value
