"""Deterministic sliding-window request counter built from sub-buckets.

The window is split into ``bucket_count`` equal sub-buckets and only one count
per non-empty sub-bucket is stored, so memory is bounded by ``bucket_count``
no matter how many requests are recorded.

Timestamps are always passed in by the caller; this module never reads a
clock. They are non-negative integers in any unit (for example milliseconds),
as long as the same unit is used for ``window``. Integers keep bucket
boundaries exact.

Sub-bucket ``i`` covers ``[i * width, (i + 1) * width)``. A query at time
``now`` counts the sub-bucket containing ``now`` and the ``bucket_count - 1``
sub-buckets before it. A sub-bucket expires as a whole, so the time actually
covered lies between ``window - width`` (exclusive) and ``window``
(inclusive). More sub-buckets give a closer approximation of an exact sliding
window.

Time may not go backwards: every timestamp must be greater than or equal to
the latest one already accepted by ``record``, ``count``, ``rate`` or
``buckets``. A rejected call leaves the counter unchanged.
"""

from __future__ import annotations

from collections import deque


def _require_int(name: str, value: object, minimum: int) -> int:
    """Return ``value`` if it is an ``int`` (not ``bool``) >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


class SlidingWindowRateCounter:
    """Count requests over a sliding window using sub-bucket counts."""

    def __init__(self, window: int, bucket_count: int) -> None:
        """Create a counter.

        ``window`` and ``bucket_count`` must be positive integers, and
        ``window`` must be an exact multiple of ``bucket_count``.

        Raises ``TypeError`` for non-integers and ``ValueError`` otherwise.
        """
        self._window = _require_int("window", window, 1)
        self._bucket_count = _require_int("bucket_count", bucket_count, 1)
        if self._window % self._bucket_count:
            raise ValueError("window must be a multiple of bucket_count")
        self._bucket_width = self._window // self._bucket_count
        # [bucket index, count] pairs, oldest first; only non-empty buckets.
        self._buckets: deque[list[int]] = deque()
        self._total = 0
        self._latest = 0

    @property
    def window(self) -> int:
        """Window length in timestamp units."""
        return self._window

    @property
    def bucket_count(self) -> int:
        """Number of sub-buckets in the window."""
        return self._bucket_count

    @property
    def bucket_width(self) -> int:
        """Length of one sub-bucket in timestamp units."""
        return self._bucket_width

    def record(self, timestamp: int, count: int = 1) -> int:
        """Record ``count`` requests at ``timestamp``; return the window total.

        Raises ``TypeError`` for non-integers and ``ValueError`` for a count
        below 1 or a negative or backwards timestamp.
        """
        amount = _require_int("count", count, 1)
        index = self._advance(timestamp)
        if self._buckets and self._buckets[-1][0] == index:
            self._buckets[-1][1] += amount
        else:
            self._buckets.append([index, amount])
        self._total += amount
        return self._total

    def count(self, now: int) -> int:
        """Return the number of requests in the window ending at ``now``."""
        self._advance(now)
        return self._total

    def rate(self, now: int) -> float:
        """Return requests per timestamp unit: ``count(now) / window``."""
        return self.count(now) / self._window

    def buckets(self, now: int) -> tuple[tuple[int, int], ...]:
        """Return ``(bucket start, count)`` for live non-empty sub-buckets.

        Entries are ordered oldest first.
        """
        self._advance(now)
        return tuple(
            (index * self._bucket_width, amount)
            for index, amount in self._buckets
        )

    def _advance(self, timestamp: int) -> int:
        """Move time to ``timestamp``, evict old buckets, return its index."""
        _require_int("timestamp", timestamp, 0)
        if timestamp < self._latest:
            raise ValueError(
                f"timestamp {timestamp} is earlier than latest {self._latest}"
            )
        self._latest = timestamp
        index = timestamp // self._bucket_width
        oldest_live = index - self._bucket_count + 1
        while self._buckets and self._buckets[0][0] < oldest_live:
            self._total -= self._buckets.popleft()[1]
        return index
