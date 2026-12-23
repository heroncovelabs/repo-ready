"""Deterministic sliding-window request counter built from sub-bucket counts.

The window of ``window_size`` time units is split into ``bucket_count`` equal
sub-buckets. A timestamp ``t`` falls into bucket ``t // bucket_width``; the
window ending at ``t`` covers that bucket and the ``bucket_count - 1`` buckets
before it. Timestamps are always injected by the caller (no clock is read), are
non-negative integers, and must never move backwards.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BucketCount:
    """Requests recorded in the sub-bucket covering ``[start, start + width)``."""

    start: int
    count: int


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


class SlidingWindowRateCounter:
    """Counts requests over a sliding window using fixed-width sub-buckets."""

    def __init__(self, window_size: int, bucket_count: int) -> None:
        _require_int("window_size", window_size)
        _require_int("bucket_count", bucket_count)
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if bucket_count <= 0:
            raise ValueError("bucket_count must be positive")
        if window_size % bucket_count != 0:
            raise ValueError("window_size must be divisible by bucket_count")
        self._window_size = window_size
        self._bucket_count = bucket_count
        self._bucket_width = window_size // bucket_count
        self._buckets: dict[int, int] = {}
        self._latest: int | None = None

    @property
    def window_size(self) -> int:
        return self._window_size

    @property
    def bucket_count(self) -> int:
        return self._bucket_count

    @property
    def bucket_width(self) -> int:
        return self._bucket_width

    def record(self, timestamp: int, count: int = 1) -> int:
        """Record ``count`` requests at ``timestamp`` and return the window total."""
        _require_int("count", count)
        if count <= 0:
            raise ValueError("count must be positive")
        index = self._advance(timestamp)
        self._buckets[index] = self._buckets.get(index, 0) + count
        return self._total()

    def count(self, timestamp: int) -> int:
        """Return the number of requests in the window ending at ``timestamp``."""
        self._advance(timestamp)
        return self._total()

    def try_acquire(self, timestamp: int, limit: int, cost: int = 1) -> bool:
        """Record ``cost`` requests only if the window total stays within ``limit``."""
        _require_int("limit", limit)
        _require_int("cost", cost)
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if cost <= 0:
            raise ValueError("cost must be positive")
        if self.count(timestamp) + cost > limit:
            return False
        self.record(timestamp, cost)
        return True

    def buckets(self, timestamp: int) -> tuple[BucketCount, ...]:
        """Return the non-empty sub-buckets in the window, oldest first."""
        self._advance(timestamp)
        return tuple(
            BucketCount(start=index * self._bucket_width, count=self._buckets[index])
            for index in sorted(self._buckets)
        )

    def _advance(self, timestamp: int) -> int:
        _require_int("timestamp", timestamp)
        if timestamp < 0:
            raise ValueError("timestamp must be non-negative")
        if self._latest is not None and timestamp < self._latest:
            raise ValueError(
                f"timestamp {timestamp} is earlier than last seen timestamp {self._latest}"
            )
        self._latest = timestamp
        current = timestamp // self._bucket_width
        oldest = current - self._bucket_count + 1
        for index in [i for i in self._buckets if i < oldest]:
            del self._buckets[index]
        return current

    def _total(self) -> int:
        return sum(self._buckets.values())
