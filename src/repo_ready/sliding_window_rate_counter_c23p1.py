"""Deterministic sliding-window request counter using sub-bucket counts.

The window of ``window_seconds`` is split into ``bucket_count`` equal
sub-buckets.  Events are recorded with an explicitly injected timestamp (no
wall-clock reads), so output depends only on the inputs::

    counter = SlidingWindowRateCounter(window_seconds=60.0, bucket_count=6)
    counter.record(0.0)
    counter.record(12.5, count=2)
    counter.total(30.0)  # -> 3

A query at time ``now`` counts events whose sub-bucket lies inside the window
``(now - window_seconds, now]`` at sub-bucket granularity.  Timestamps must be
finite and must never move backwards: each ``record`` and ``total`` call must
use a time at or after every previously seen timestamp.  Invalid input raises
``ValueError`` (or ``TypeError`` for wrong types) without modifying the
counter.
"""

from __future__ import annotations

import math
from collections import deque

DEFAULT_BUCKET_COUNT = 10


def _validate_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


class SlidingWindowRateCounter:
    """Counts events inside a sliding window using fixed sub-buckets."""

    def __init__(
        self,
        window_seconds: float,
        bucket_count: int = DEFAULT_BUCKET_COUNT,
    ) -> None:
        window = _validate_number("window_seconds", window_seconds)
        if window <= 0:
            raise ValueError("window_seconds must be greater than zero")
        if isinstance(bucket_count, bool) or not isinstance(bucket_count, int):
            raise TypeError("bucket_count must be an integer")
        if bucket_count < 1:
            raise ValueError("bucket_count must be at least 1")
        self._window = window
        self._bucket_count = bucket_count
        self._buckets: deque[tuple[int, int]] = deque()
        self._latest: float | None = None

    @property
    def window_seconds(self) -> float:
        """Length of the sliding window in seconds."""
        return self._window

    @property
    def bucket_count(self) -> int:
        """Number of sub-buckets the window is divided into."""
        return self._bucket_count

    def _bucket_index(self, timestamp: float) -> int:
        return math.floor(timestamp * self._bucket_count / self._window)

    def _check_time(self, timestamp: object) -> float:
        now = _validate_number("timestamp", timestamp)
        if self._latest is not None and now < self._latest:
            raise ValueError("timestamp must not be earlier than a previous timestamp")
        return now

    def _evict(self, current_index: int) -> None:
        cutoff = current_index - self._bucket_count
        while self._buckets and self._buckets[0][0] <= cutoff:
            self._buckets.popleft()

    def record(self, timestamp: float, count: int = 1) -> None:
        """Record ``count`` events occurring at ``timestamp``."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("count must be an integer")
        if count < 1:
            raise ValueError("count must be at least 1")
        now = self._check_time(timestamp)
        index = self._bucket_index(now)
        self._evict(index)
        if self._buckets and self._buckets[-1][0] == index:
            last_index, last_count = self._buckets[-1]
            self._buckets[-1] = (last_index, last_count + count)
        else:
            self._buckets.append((index, count))
        self._latest = now

    def total(self, now: float) -> int:
        """Return the number of events inside the window ending at ``now``."""
        current = self._check_time(now)
        index = self._bucket_index(current)
        self._evict(index)
        self._latest = current
        return sum(bucket_count for _, bucket_count in self._buckets)
