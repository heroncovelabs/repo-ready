"""Fixed-window request counting per tenant key.

Time is divided into consecutive windows of ``window_seconds`` starting at the
epoch (``0``).  Window ``n`` covers ``[n * window_seconds, (n + 1) * window_seconds)``
so rollover is a pure function of the supplied timestamp: no wall clock is read
and the same sequence of calls always yields the same results.

Each key keeps only its current window.  A request for a key whose stored window
is older than the request's window starts a fresh count.  Requests are admitted
while ``count + cost <= limit``; rejected requests are not counted.  Timestamps
must not move backwards for a key, since a fixed-window counter cannot honour a
window that has already been closed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Number = int | float


@dataclass(frozen=True)
class QuotaStatus:
    """Outcome of a quota check for one tenant key within one window."""

    key: str
    allowed: bool
    count: int
    limit: int
    remaining: int
    window_index: int
    window_start: Number
    window_end: Number

    @property
    def reset_at(self) -> Number:
        """Timestamp at which the current window closes and the count resets."""
        return self.window_end


class QuotaWindowLedger:
    """Count requests per key in fixed windows of ``window_seconds``."""

    def __init__(self, limit: int, window_seconds: int) -> None:
        self._limit = _check_positive_int(limit, "limit")
        self._window_seconds = _check_positive_int(window_seconds, "window_seconds")
        self._windows: dict[str, tuple[int, int]] = {}

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_seconds(self) -> int:
        return self._window_seconds

    def record(self, key: str, now: Number, cost: int = 1) -> QuotaStatus:
        """Count a request for ``key`` at time ``now`` if it fits in the window.

        Returns a :class:`QuotaStatus`.  When ``allowed`` is false the request is
        not counted and the stored count is unchanged.
        """
        key = _check_key(key)
        now = _check_time(now)
        cost = _check_positive_int(cost, "cost")
        index = self._window_index(now)
        count = self._current_count(key, index, now)
        allowed = count + cost <= self._limit
        if allowed:
            count += cost
            self._windows[key] = (index, count)
        return self._status(key, allowed, count, index)

    def remaining(self, key: str, now: Number) -> int:
        """Return the quota left for ``key`` in the window containing ``now``.

        Does not consume quota.  Unknown keys and keys whose stored window has
        expired report the full ``limit``.
        """
        key = _check_key(key)
        now = _check_time(now)
        index = self._window_index(now)
        return self._limit - self._current_count(key, index, now)

    def status(self, key: str, now: Number) -> QuotaStatus:
        """Return the current window's status for ``key`` without consuming quota."""
        key = _check_key(key)
        now = _check_time(now)
        index = self._window_index(now)
        count = self._current_count(key, index, now)
        return self._status(key, count + 1 <= self._limit, count, index)

    def reset(self, key: str) -> None:
        """Forget all counting state for ``key``."""
        self._windows.pop(_check_key(key), None)

    def _window_index(self, now: Number) -> int:
        return math.floor(now / self._window_seconds)

    def _current_count(self, key: str, index: int, now: Number) -> int:
        stored = self._windows.get(key)
        if stored is None:
            return 0
        stored_index, count = stored
        if index < stored_index:
            raise ValueError(
                "timestamp moves backwards before the stored window for this key"
            )
        if index > stored_index:
            return 0
        return count

    def _status(self, key: str, allowed: bool, count: int, index: int) -> QuotaStatus:
        start = index * self._window_seconds
        return QuotaStatus(
            key=key,
            allowed=allowed,
            count=count,
            limit=self._limit,
            remaining=self._limit - count,
            window_index=index,
            window_start=start,
            window_end=start + self._window_seconds,
        )


def _check_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError("key must be a str")
    if not key:
        raise ValueError("key must not be empty")
    return key


def _check_time(now: object) -> Number:
    if isinstance(now, bool) or not isinstance(now, (int, float)):
        raise TypeError("now must be an int or float")
    if isinstance(now, float) and not math.isfinite(now):
        raise ValueError("now must be finite")
    if now < 0:
        raise ValueError("now must not be negative")
    return now
