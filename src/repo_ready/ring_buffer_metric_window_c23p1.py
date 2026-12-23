"""Fixed-capacity numeric ring buffer with exact window statistics.

:class:`RingBufferMetricWindow` keeps the most recent ``capacity`` samples,
evicting the oldest one once full, and reports the min, max, mean and
nearest-rank percentiles of the samples currently held::

    window = RingBufferMetricWindow(3)
    window.extend([10, 20, 30, 40])  # holds 20, 30, 40
    window.mean()                    # 30.0
    window.percentile(50)            # 30

Samples must be finite ``int`` or ``float`` values (``bool`` is rejected) and
are stored unchanged.  ``min``, ``max`` and ``percentile`` return stored
samples; ``mean`` is computed with rational arithmetic, so it does not suffer
from accumulated rounding error or intermediate overflow.
"""

from __future__ import annotations

import math
from collections import deque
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
        self._samples: deque[int | float] = deque(maxlen=capacity)
        self._capacity = capacity

    @property
    def capacity(self) -> int:
        """Maximum number of samples the window holds."""
        return self._capacity

    def __len__(self) -> int:
        """Number of samples currently held."""
        return len(self._samples)

    def values(self) -> tuple[int | float, ...]:
        """Return the held samples, ordered from oldest to newest."""
        return tuple(self._samples)

    def add(self, value: int | float) -> None:
        """Append ``value``, evicting the oldest sample if the window is full.

        Raises ``TypeError`` if ``value`` is not an ``int`` or ``float`` and
        ``ValueError`` if it is NaN or infinite.
        """
        self._samples.append(_validate_sample(value))

    def extend(self, values: Iterable[int | float]) -> None:
        """Append every item of ``values`` in iteration order.

        The update is all-or-nothing: if any item is invalid, the error that
        :meth:`add` would raise is raised and the window is left unchanged.
        """
        validated = [_validate_sample(value) for value in values]
        self._samples.extend(validated)

    def clear(self) -> None:
        """Remove all samples, keeping the capacity."""
        self._samples.clear()

    def min(self) -> int | float:
        """Return the smallest held sample.

        Raises ``ValueError`` if the window is empty.
        """
        self._require_samples()
        return min(self._samples)

    def max(self) -> int | float:
        """Return the largest held sample.

        Raises ``ValueError`` if the window is empty.
        """
        self._require_samples()
        return max(self._samples)

    def mean(self) -> float:
        """Return the arithmetic mean, rounded once to the nearest float.

        Raises ``ValueError`` if the window is empty and ``OverflowError`` if
        the mean of very large integers does not fit in a float.
        """
        self._require_samples()
        total = sum((Fraction(value) for value in self._samples), Fraction(0))
        return float(total / len(self._samples))

    def percentile(self, percent: int | float) -> int | float:
        """Return the nearest-rank percentile of the held samples.

        The result is the sample at 1-based rank
        ``ceil(percent / 100 * len(self))`` in ascending order; ``percent=0``
        returns the minimum.  A float ``percent`` is read as its shortest
        decimal form, so ``99.9`` means exactly 999/1000.

        Raises ``TypeError`` if ``percent`` is not an ``int`` or ``float``, and
        ``ValueError`` if it is outside ``[0, 100]`` (including NaN) or the
        window is empty.
        """
        if isinstance(percent, bool) or not isinstance(percent, (int, float)):
            raise TypeError("percent must be an int or float")
        if not 0 <= percent <= 100:
            raise ValueError("percent must be between 0 and 100")
        self._require_samples()
        exact = Fraction(
            float.__repr__(percent) if isinstance(percent, float) else percent
        )
        rank = max(1, math.ceil(exact * len(self._samples) / 100))
        return sorted(self._samples)[rank - 1]

    def _require_samples(self) -> None:
        if not self._samples:
            raise ValueError("window is empty")


def _validate_sample(value: int | float) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("sample must be an int or float")
    # Integers are always finite; math.isfinite would overflow on huge ones.
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("sample must be finite")
    return value
