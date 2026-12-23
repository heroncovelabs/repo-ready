"""Deterministic sliding-window request counter using sub-bucket counts.

The window of ``window_s`` seconds is split into ``buckets`` equal sub-buckets.
All timestamps are injected explicitly (seconds, finite, non-negative) and the
clock is never read.  Timestamps must be non-decreasing across calls.  A bucket
with index ``i = floor(ts / bucket_s)`` is counted while ``i > current - buckets``.
"""

from __future__ import annotations

import math


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


class SlidingWindowRateCounter:
    """Counts events within a trailing window using sub-bucket counts."""

    def __init__(self, window_s: float, buckets: int) -> None:
        window = _check_number(window_s, "window_s")
        if window <= 0:
            raise ValueError("window_s must be positive")
        if isinstance(buckets, bool) or not isinstance(buckets, int):
            raise TypeError("buckets must be an integer")
        if buckets < 1:
            raise ValueError("buckets must be at least 1")
        self._window_s = window
        self._buckets = buckets
        self._bucket_s = window / buckets
        self._counts: dict[int, int] = {}
        self._latest: float | None = None

    @property
    def window_s(self) -> float:
        return self._window_s

    @property
    def buckets(self) -> int:
        return self._buckets

    def _index(self, timestamp: float, name: str = "timestamp") -> tuple[float, int]:
        ts = _check_number(timestamp, name)
        if ts < 0:
            raise ValueError(f"{name} must be non-negative")
        return ts, math.floor(ts / self._bucket_s)

    def _advance(self, ts: float) -> int:
        if self._latest is not None and ts < self._latest:
            raise ValueError("timestamp must not go backwards")
        self._latest = ts
        idx = math.floor(ts / self._bucket_s)
        self._evict(idx)
        return idx

    def _evict(self, idx: int) -> None:
        cutoff = idx - self._buckets
        for key in [k for k in self._counts if k <= cutoff]:
            del self._counts[key]

    def record(self, timestamp: float, count: int = 1) -> int:
        """Record ``count`` requests at ``timestamp``; return the window total."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("count must be an integer")
        if count < 1:
            raise ValueError("count must be at least 1")
        ts, _ = self._index(timestamp)
        idx = self._advance(ts)
        self._counts[idx] = self._counts.get(idx, 0) + count
        return sum(self._counts.values())

    def count(self, timestamp: float) -> int:
        """Return the number of requests in the window ending at ``timestamp``."""
        ts, _ = self._index(timestamp)
        idx = self._advance(ts)
        return sum(c for k, c in self._counts.items() if k > idx - self._buckets)

    def allow(self, timestamp: float, limit: int) -> bool:
        """Record one request if the window total is below ``limit``."""
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an integer")
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if self.count(timestamp) >= limit:
            return False
        self.record(timestamp)
        return True

    def snapshot(self) -> list[tuple[int, int]]:
        """Return sorted ``(bucket_index, count)`` pairs currently retained."""
        return sorted(self._counts.items())
