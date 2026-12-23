"""Deterministic token-bucket rate limiter driven by injected timestamps.

The limiter never reads a clock itself. Callers pass a monotonic float
timestamp (for example ``time.monotonic()`` in production, or fixed values in
tests) to every operation, which keeps behaviour fully reproducible.
"""

from __future__ import annotations

import math


def _check_number(name: str, value: object) -> float:
    """Return ``value`` as a float, rejecting bools, non-numbers and NaN/inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}")
    return number


class TokenBucketRateLimiter:
    """Token bucket with a fixed capacity and a constant refill rate.

    The bucket starts full at ``start``. Tokens accrue at ``refill_rate`` per
    second but never exceed ``capacity``. Every method that depends on time
    takes an explicit ``now`` timestamp; timestamps must be non-decreasing
    across calls, mirroring a monotonic clock.
    """

    def __init__(self, capacity: float, refill_rate: float, start: float = 0.0) -> None:
        capacity_value = _check_number("capacity", capacity)
        refill_value = _check_number("refill_rate", refill_rate)
        start_value = _check_number("start", start)
        if capacity_value <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity_value!r}")
        if refill_value < 0:
            raise ValueError(f"refill_rate must be >= 0, got {refill_value!r}")
        self._capacity = capacity_value
        self._refill_rate = refill_value
        self._tokens = capacity_value
        self._last = start_value

    @property
    def capacity(self) -> float:
        return self._capacity

    @property
    def refill_rate(self) -> float:
        return self._refill_rate

    def _advance(self, now: object) -> float:
        """Refill up to ``now`` and return the timestamp that was applied."""
        now_value = _check_number("now", now)
        if now_value < self._last:
            raise ValueError(
                f"now must not go backwards: {now_value!r} < {self._last!r}"
            )
        elapsed = now_value - self._last
        if elapsed > 0 and self._refill_rate > 0:
            self._tokens = min(
                self._capacity, self._tokens + elapsed * self._refill_rate
            )
        self._last = now_value
        return now_value

    def _check_tokens(self, tokens: object) -> float:
        amount = _check_number("tokens", tokens)
        if amount <= 0:
            raise ValueError(f"tokens must be > 0, got {amount!r}")
        if amount > self._capacity:
            raise ValueError(
                f"tokens {amount!r} exceeds bucket capacity {self._capacity!r}"
            )
        return amount

    def available(self, now: float) -> float:
        """Return the number of tokens available at ``now`` (does not consume)."""
        self._advance(now)
        return self._tokens

    def try_acquire(self, now: float, tokens: float = 1.0) -> bool:
        """Consume ``tokens`` at ``now`` if enough are available.

        Returns ``True`` and deducts the tokens on success; returns ``False``
        and leaves the bucket unchanged otherwise.
        """
        amount = self._check_tokens(tokens)
        self._advance(now)
        if self._tokens + 1e-12 >= amount:
            self._tokens = max(0.0, self._tokens - amount)
            return True
        return False

    def time_until_available(self, now: float, tokens: float = 1.0) -> float:
        """Seconds to wait from ``now`` until ``tokens`` can be acquired.

        Returns ``0.0`` if they are available now, and ``math.inf`` if the
        bucket never refills (``refill_rate == 0``) and lacks the tokens.
        """
        amount = self._check_tokens(tokens)
        self._advance(now)
        deficit = amount - self._tokens
        if deficit <= 1e-12:
            return 0.0
        if self._refill_rate == 0:
            return math.inf
        return deficit / self._refill_rate
