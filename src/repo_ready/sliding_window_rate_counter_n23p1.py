"""Deterministic sliding-window request counter backed by sub-bucket counts.

The window of ``window_size`` time units is split into ``bucket_count``
equal-width sub-buckets. Every timestamp is supplied explicitly by the caller
(no wall clock is read), so results depend only on the inputs. A timestamp
``t`` falls in bucket ``t // bucket_width``; the window at time ``t`` covers
the ``bucket_count`` most recent buckets, ending with the bucket holding ``t``.

Timestamps must be non-negative integers and must never go backwards.
"""

from __future__ import annotations

from collections import deque


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


class SlidingWindowRateCounter:
    """Count events over a sliding window using fixed sub-buckets."""

    def __init__(self, window_size: int, bucket_count: int) -> None:
        window_size = _require_int("window_size", window_size, 1)
        bucket_count = _require_int("bucket_count", bucket_count, 1)
        if window_size % bucket_count != 0:
            raise ValueError(
                f"window_size ({window_size}) must be divisible by "
                f"bucket_count ({bucket_count})"
            )
        self._window_size = window_size
        self._bucket_count = bucket_count
        self._bucket_width = window_size // bucket_count
        self._buckets: deque[tuple[int, int]] = deque()
        self._last_timestamp: int | None = None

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
        """Add ``count`` events at ``timestamp`` and return the window total."""
        count = _require_int("count", count, 1)
        index = self._advance(timestamp)
        if self._buckets and self._buckets[-1][0] == index:
            _, existing = self._buckets.pop()
            count += existing
        self._buckets.append((index, count))
        return self._total()

    def count(self, timestamp: int) -> int:
        """Return the number of events in the window ending at ``timestamp``."""
        self._advance(timestamp)
        return self._total()

    def try_record(self, timestamp: int, limit: int, count: int = 1) -> bool:
        """Record ``count`` events only if the window total stays within ``limit``."""
        limit = _require_int("limit", limit, 0)
        count = _require_int("count", count, 1)
        if self.count(timestamp) + count > limit:
            return False
        self.record(timestamp, count)
        return True

    def bucket_snapshot(self) -> list[tuple[int, int]]:
        """Return live ``(bucket_start, count)`` pairs in ascending order."""
        return [(index * self._bucket_width, total) for index, total in self._buckets]

    def _advance(self, timestamp: int) -> int:
        timestamp = _require_int("timestamp", timestamp, 0)
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError(
                f"timestamp {timestamp} is earlier than last seen "
                f"timestamp {self._last_timestamp}"
            )
        self._last_timestamp = timestamp
        index = timestamp // self._bucket_width
        oldest_live = index - self._bucket_count + 1
        while self._buckets and self._buckets[0][0] < oldest_live:
            self._buckets.popleft()
        return index

    def _total(self) -> int:
        return sum(total for _, total in self._buckets)
