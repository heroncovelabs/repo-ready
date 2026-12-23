"""Deterministic sliding-window request counter built from sub-buckets.

A :class:`SlidingWindowCounter` divides a window of ``window_size`` integer
time units into ``bucket_count`` equal sub-buckets.  Each request is added to
the sub-bucket containing its timestamp, and the windowed total is the sum of
the ``bucket_count`` most recent sub-buckets ending at the bucket holding
``now``.  Expiry therefore happens one whole sub-bucket at a time.

The counter never reads a clock: every operation takes an explicit ``now``
timestamp (any integer unit, e.g. seconds or milliseconds).  Timestamps must
be non-decreasing across calls, so the result depends only on the sequence of
calls.  Invalid arguments raise :class:`RateCounterError`.
"""

from __future__ import annotations


class RateCounterError(ValueError):
    """Raised for invalid counter configuration or call arguments."""


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RateCounterError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise RateCounterError(f"{name} must be >= {minimum}, got {value}")
    return value


class SlidingWindowCounter:
    """Count events in a sliding window using fixed-width sub-buckets."""

    def __init__(self, window_size: int, bucket_count: int) -> None:
        window_size = _require_int("window_size", window_size, 1)
        bucket_count = _require_int("bucket_count", bucket_count, 1)
        if window_size % bucket_count != 0:
            raise RateCounterError(
                f"window_size {window_size} must be divisible by "
                f"bucket_count {bucket_count}"
            )
        self._window_size = window_size
        self._bucket_count = bucket_count
        self._bucket_width = window_size // bucket_count
        self._buckets: dict[int, int] = {}
        self._last_now: int | None = None

    @property
    def window_size(self) -> int:
        return self._window_size

    @property
    def bucket_count(self) -> int:
        return self._bucket_count

    @property
    def bucket_width(self) -> int:
        return self._bucket_width

    def record(self, now: int, count: int = 1) -> int:
        """Add ``count`` events at ``now`` and return the new windowed total."""
        count = _require_int("count", count, 1)
        self._advance(now)
        index = now // self._bucket_width
        self._buckets[index] = self._buckets.get(index, 0) + count
        return self._total()

    def try_record(self, now: int, limit: int, count: int = 1) -> bool:
        """Record ``count`` events only if the total stays within ``limit``.

        Returns ``True`` when the events were recorded, ``False`` when doing
        so would push the windowed total above ``limit`` (nothing is stored).
        """
        limit = _require_int("limit", limit, 0)
        count = _require_int("count", count, 1)
        self._advance(now)
        if self._total() + count > limit:
            return False
        index = now // self._bucket_width
        self._buckets[index] = self._buckets.get(index, 0) + count
        return True

    def count(self, now: int) -> int:
        """Return the number of events in the window ending at ``now``."""
        self._advance(now)
        return self._total()

    def snapshot(self, now: int) -> tuple[tuple[int, int], ...]:
        """Return ``(bucket_start, count)`` pairs in the window, oldest first."""
        self._advance(now)
        return tuple(
            (index * self._bucket_width, self._buckets[index])
            for index in sorted(self._buckets)
        )

    def _advance(self, now: int) -> None:
        now = _require_int("now", now, 0)
        if self._last_now is not None and now < self._last_now:
            raise RateCounterError(
                f"now must be non-decreasing: {now} < previous {self._last_now}"
            )
        self._last_now = now
        oldest = now // self._bucket_width - self._bucket_count + 1
        for index in [index for index in self._buckets if index < oldest]:
            del self._buckets[index]

    def _total(self) -> int:
        return sum(self._buckets.values())
