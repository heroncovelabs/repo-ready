"""Deterministic token-bucket rate limiter driven by injected timestamps.

The limiter never reads a clock; every call receives a monotonic float
``now`` value (seconds).  Timestamps must be finite and non-decreasing.
"""

from __future__ import annotations

import math


def _check_number(name: str, value: object, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    if positive and v <= 0:
        raise ValueError(f"{name} must be > 0")
    return v


class TokenBucket:
    """Token bucket with ``capacity`` tokens refilled at ``refill_rate``/s.

    The bucket starts full at timestamp ``start``.
    """

    def __init__(self, capacity: float, refill_rate: float, start: float = 0.0) -> None:
        self._capacity = _check_number("capacity", capacity, positive=True)
        self._rate = _check_number("refill_rate", refill_rate, positive=True)
        self._last = _check_number("start", start, positive=False)
        self._tokens = self._capacity

    @property
    def capacity(self) -> float:
        return self._capacity

    @property
    def refill_rate(self) -> float:
        return self._rate

    def _advance(self, now: float) -> None:
        t = _check_number("now", now, positive=False)
        if t < self._last:
            raise ValueError("now must not go backwards")
        self._tokens = min(self._capacity, self._tokens + (t - self._last) * self._rate)
        self._last = t

    def available(self, now: float) -> float:
        """Return tokens available at ``now`` (advances internal time)."""
        self._advance(now)
        return self._tokens

    def try_acquire(self, now: float, tokens: float = 1.0) -> bool:
        """Consume ``tokens`` if available; return whether it succeeded."""
        need = _check_number("tokens", tokens, positive=True)
        if need > self._capacity:
            raise ValueError("tokens exceeds capacity")
        self._advance(now)
        if self._tokens >= need:
            self._tokens -= need
            return True
        return False

    def time_until_available(self, now: float, tokens: float = 1.0) -> float:
        """Seconds from ``now`` until ``tokens`` can be acquired (0.0 if now)."""
        need = _check_number("tokens", tokens, positive=True)
        if need > self._capacity:
            raise ValueError("tokens exceeds capacity")
        self._advance(now)
        if self._tokens >= need:
            return 0.0
        return (need - self._tokens) / self._rate
