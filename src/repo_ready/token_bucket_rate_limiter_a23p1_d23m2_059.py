"""Deterministic token-bucket rate limiter driven by injected timestamps."""

from __future__ import annotations

import math


def _check_number(name: str, value: object, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if positive and number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


class TokenBucket:
    """Token bucket; time is supplied by callers as monotonic floats."""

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
        now = _check_number("now", now, positive=False)
        if now < self._last:
            raise ValueError("now must not go backwards")
        elapsed = now - self._last
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last = now

    def _cost(self, tokens: float) -> float:
        cost = _check_number("tokens", tokens, positive=True)
        if cost > self._capacity:
            raise ValueError("tokens exceeds capacity")
        return cost

    def available(self, now: float) -> float:
        """Return tokens available at ``now`` (advances the clock)."""
        self._advance(now)
        return self._tokens

    def try_acquire(self, now: float, tokens: float = 1.0) -> bool:
        """Consume ``tokens`` if available; return whether it succeeded."""
        cost = self._cost(tokens)
        self._advance(now)
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False

    def time_until_available(self, now: float, tokens: float = 1.0) -> float:
        """Seconds from ``now`` until ``tokens`` can be acquired (0.0 if now)."""
        cost = self._cost(tokens)
        self._advance(now)
        if self._tokens >= cost:
            return 0.0
        return (cost - self._tokens) / self._rate
