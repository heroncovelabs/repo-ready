"""Deterministic sliding-window request counter built on sub-buckets.

The window is split into ``bucket_count`` equal sub-buckets aligned to
timestamp zero. Bucket ``i`` covers the half-open interval
``[i * width, (i + 1) * width)`` where ``width = window_seconds / bucket_count``.
The total at time ``t`` is the sum of the bucket holding ``t`` and the
``bucket_count - 1`` buckets before it, so requests expire a whole bucket at a
time.

Timestamps are always supplied by the caller; no clock is read. They must not
go backwards across calls, because expired buckets are discarded. Bucket
indices are computed with exact rational arithmetic on the given values (a
float is taken at its exact binary value).
"""

from __future__ import annotations

import math
from collections import deque
from fractions import Fraction


def _require_real(value: object, name: str) -> None:
    """Require a finite int or float (bool is not accepted)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def _require_positive_int(value: object, name: str) -> None:
    """Require an int of at least one (bool is not accepted)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")


class SlidingWindowRateCounter:
    """Count requests over a sliding window using at most ``bucket_count`` buckets."""

    def __init__(self, window_seconds: int | float, bucket_count: int) -> None:
        """Create an empty counter.

        Raises:
            TypeError: if an argument has the wrong type.
            ValueError: if ``window_seconds`` is not finite and positive, or
                ``bucket_count`` is less than one.
        """
        _require_real(window_seconds, "window_seconds")
        if window_seconds <= 0:
            raise ValueError(f"window_seconds must be positive, got {window_seconds!r}")
        _require_positive_int(bucket_count, "bucket_count")
        self._bucket_count = bucket_count
        self._width = Fraction(window_seconds) / bucket_count
        # (bucket index, request count), oldest first; only non-empty buckets.
        self._buckets: deque[tuple[int, int]] = deque()
        self._total = 0
        self._latest: int | float | None = None

    def record(self, timestamp: int | float, requests: int = 1) -> int:
        """Record ``requests`` at ``timestamp`` and return the window total.

        Raises:
            TypeError: if an argument has the wrong type.
            ValueError: if ``timestamp`` is not finite or is earlier than a
                previous one, or ``requests`` is less than one.

        A rejected call leaves the counter unchanged.
        """
        _require_positive_int(requests, "requests")
        index = self._advance(timestamp)
        if self._buckets and self._buckets[-1][0] == index:
            self._buckets[-1] = (index, self._buckets[-1][1] + requests)
        else:
            self._buckets.append((index, requests))
        self._total += requests
        return self._total

    def count(self, timestamp: int | float) -> int:
        """Return the window total as of ``timestamp``.

        The query moves the counter's time forward, so later calls must not use
        an earlier timestamp.

        Raises:
            TypeError: if ``timestamp`` is not an int or float.
            ValueError: if ``timestamp`` is not finite or is earlier than a
                previous one.
        """
        self._advance(timestamp)
        return self._total

    def _advance(self, timestamp: int | float) -> int:
        """Validate ``timestamp``, drop expired buckets and return its bucket."""
        _require_real(timestamp, "timestamp")
        if self._latest is not None and timestamp < self._latest:
            raise ValueError(
                f"timestamp {timestamp!r} is earlier than previous {self._latest!r}"
            )
        self._latest = timestamp
        index = math.floor(Fraction(timestamp) / self._width)
        oldest_live = index - self._bucket_count + 1
        while self._buckets and self._buckets[0][0] < oldest_live:
            self._total -= self._buckets.popleft()[1]
        return index
