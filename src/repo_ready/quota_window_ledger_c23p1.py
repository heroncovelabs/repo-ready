"""Fixed-window request quota ledger keyed by tenant.

Each tenant key owns a counter that resets when the fixed window it belongs
to ends.  Windows are aligned to multiples of ``window_seconds`` on the
integer clock supplied by the caller, so rollover is deterministic and does
not depend on wall-clock time or on when the first request arrived.

The clock is supplied explicitly as a non-negative integer and must never go
backwards across calls on the same ledger; a regression raises ``ValueError``.
Rejected consumptions are not counted against the quota.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuotaStatus:
    """Snapshot of a tenant's quota within its current fixed window."""

    key: str
    window_start: int
    window_end: int
    used: int
    limit: int
    remaining: int
    allowed: bool


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


class QuotaWindowLedger:
    """Track fixed-window request counts per tenant key.

    ``limit`` requests are allowed per tenant in each window of
    ``window_seconds`` ticks.  Window ``n`` covers the half-open interval
    ``[n * window_seconds, (n + 1) * window_seconds)``.
    """

    def __init__(self, limit: int, window_seconds: int) -> None:
        self._limit = _check_int("limit", limit, 1)
        self._window_seconds = _check_int("window_seconds", window_seconds, 1)
        self._counts: dict[str, tuple[int, int]] = {}
        self._last_now: int | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_seconds(self) -> int:
        return self._window_seconds

    def window_start(self, now: int) -> int:
        """Return the start of the fixed window containing ``now``."""
        _check_int("now", now, 0)
        return now - (now % self._window_seconds)

    def _validate_now(self, now: object) -> int:
        checked = _check_int("now", now, 0)
        if self._last_now is not None and checked < self._last_now:
            raise ValueError(
                f"now must not go backwards: got {checked}, last was {self._last_now}"
            )
        return checked

    def _current(self, key: str, window_start: int) -> int:
        stored = self._counts.get(key)
        if stored is None or stored[0] != window_start:
            return 0
        return stored[1]

    def _snapshot(self, key: str, window_start: int, used: int, allowed: bool) -> QuotaStatus:
        return QuotaStatus(
            key=key,
            window_start=window_start,
            window_end=window_start + self._window_seconds,
            used=used,
            limit=self._limit,
            remaining=max(self._limit - used, 0),
            allowed=allowed,
        )

    def status(self, key: str, now: int) -> QuotaStatus:
        """Report the quota for ``key`` at ``now`` without consuming any of it."""
        checked_key = _check_key(key)
        checked_now = self._validate_now(now)
        start = checked_now - (checked_now % self._window_seconds)
        used = self._current(checked_key, start)
        self._last_now = checked_now
        return self._snapshot(checked_key, start, used, used < self._limit)

    def consume(self, key: str, now: int, amount: int = 1) -> QuotaStatus:
        """Try to consume ``amount`` units for ``key`` at ``now``.

        If the request fits in the remaining quota of the current window it is
        counted and ``allowed`` is True.  Otherwise nothing is counted and
        ``allowed`` is False.  ``amount`` must be at least 1.
        """
        checked_key = _check_key(key)
        checked_now = self._validate_now(now)
        checked_amount = _check_int("amount", amount, 1)
        start = checked_now - (checked_now % self._window_seconds)
        used = self._current(checked_key, start)
        self._last_now = checked_now
        if used + checked_amount > self._limit:
            return self._snapshot(checked_key, start, used, False)
        used += checked_amount
        self._counts[checked_key] = (start, used)
        return self._snapshot(checked_key, start, used, True)

    def reset(self, key: str) -> None:
        """Forget all counts recorded for ``key``."""
        self._counts.pop(_check_key(key), None)
