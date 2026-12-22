"""Deterministic sliding-window request counter using sub-bucket counts.

The window of ``window_seconds`` is split into ``buckets`` equal sub-buckets of
``window_seconds / buckets`` seconds each.  Every recorded event is added to the
sub-bucket that contains its timestamp, and a count query sums the sub-buckets
that still overlap the window ending at ``now``.  Timestamps are always injected
by the caller; no wall clock is read, so output depends only on the inputs.

Timestamps must be finite real numbers and must be non-decreasing across calls
to :meth:`SlidingWindowRateCounter.record` and :meth:`SlidingWindowRateCounter.count`.
Invalid input raises ``TypeError`` (wrong type) or ``ValueError`` (bad value).
"""

from __future__ import annotations

import math
from collections import deque

DEFAULT_BUCKETS = 10


def _check_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("count must be an int")
    if value < 0:
        raise ValueError("count must be non-negative")
    return value


class SlidingWindowRateCounter:
    """Count events that occurred within the last ``window_seconds`` seconds.

    The window ending at ``now`` covers every sub-bucket whose index lies in
    ``[floor(now / width) - buckets + 1, floor(now / width)]``, where
    ``width = window_seconds / buckets``.  Sub-buckets outside that range are
    evicted, so memory stays bounded by ``buckets`` entries.
    """

    def __init__(self, window_seconds: float, buckets: int = DEFAULT_BUCKETS) -> None:
        window = _check_real(window_seconds, "window_seconds")
        if window <= 0:
            raise ValueError("window_seconds must be positive")
        if isinstance(buckets, bool) or not isinstance(buckets, int):
            raise TypeError("buckets must be an int")
        if buckets < 1:
            raise ValueError("buckets must be at least 1")
        self._window = window
        self._buckets = buckets
        self._width = window / buckets
        self._queue: deque[tuple[int, int]] = deque()
        self._total = 0
        self._last: float | None = None

    @property
    def window_seconds(self) -> float:
        """Length of the sliding window in seconds."""
        return self._window

    @property
    def buckets(self) -> int:
        """Number of sub-buckets the window is split into."""
        return self._buckets

    def record(self, timestamp: float, count: int = 1) -> None:
        """Add ``count`` events that happened at ``timestamp``."""
        value = _check_count(count)
        current = self._advance(timestamp)
        if value == 0:
            return
        if self._queue and self._queue[-1][0] == current:
            index, existing = self._queue.pop()
            self._queue.append((index, existing + value))
        else:
            self._queue.append((current, value))
        self._total += value

    def count(self, now: float) -> int:
        """Return the number of events within the window ending at ``now``."""
        self._advance(now)
        return self._total

    def _advance(self, timestamp: float) -> int:
        """Validate ``timestamp``, evict expired sub-buckets and return its index."""
        now = _check_real(timestamp, "timestamp")
        if self._last is not None and now < self._last:
            raise ValueError("timestamp must not be earlier than the previous timestamp")
        self._last = now
        current = math.floor(now / self._width)
        oldest = current - self._buckets + 1
        while self._queue and self._queue[0][0] < oldest:
            _, expired = self._queue.popleft()
            self._total -= expired
        return current
