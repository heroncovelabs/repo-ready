"""Deterministic token-bucket rate limiter driven by injected timestamps.

Pure standard library.  :class:`TokenBucket` holds up to ``capacity`` tokens
and refills continuously at ``refill_rate`` tokens per second.  The caller
supplies every timestamp (a monotonic float, in seconds), so the limiter never
reads a clock and identical inputs always give identical results.

- The bucket starts full at timestamp ``start`` (default ``0.0``).
- :meth:`TokenBucket.try_acquire` takes ``tokens`` (default ``1.0``) if enough
  are available and reports how long to wait otherwise.
- :meth:`TokenBucket.available` and :meth:`TokenBucket.time_until` inspect the
  bucket without taking tokens.

Timestamps must never move backwards; an earlier timestamp than the last one
seen raises :class:`ValueError`.  Malformed numbers (non-finite, boolean,
non-numeric, out-of-range) also raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["AcquireResult", "TokenBucket"]


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one :meth:`TokenBucket.try_acquire` call.

    ``allowed`` is ``True`` when the tokens were taken.  ``tokens_remaining``
    is the level after the call.  ``retry_after`` is the number of seconds
    until the request would succeed (``0.0`` when allowed).
    """

    allowed: bool
    tokens_remaining: float
    retry_after: float


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _number(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be greater than zero, got {value!r}")
    return number


class TokenBucket:
    """A token bucket with injected, monotonic float timestamps."""

    def __init__(self, *, capacity: float, refill_rate: float, start: float = 0.0) -> None:
        """Create a full bucket.

        ``capacity`` and ``refill_rate`` must be finite and greater than zero;
        ``start`` must be finite.  Raises :class:`ValueError` otherwise.
        """
        self._capacity = _positive(capacity, "capacity")
        self._refill_rate = _positive(refill_rate, "refill_rate")
        self._last = _number(start, "start")
        self._tokens = self._capacity

    @property
    def capacity(self) -> float:
        return self._capacity

    @property
    def refill_rate(self) -> float:
        return self._refill_rate

    def _advance(self, now: object) -> None:
        timestamp = _number(now, "now")
        if timestamp < self._last:
            raise ValueError(
                f"now must not move backwards: {timestamp!r} < {self._last!r}"
            )
        elapsed = timestamp - self._last
        self._tokens = min(self._capacity, self._tokens + elapsed * self._refill_rate)
        self._last = timestamp

    @staticmethod
    def _cost(tokens: object, capacity: float) -> float:
        cost = _positive(tokens, "tokens")
        if cost > capacity:
            raise ValueError(f"tokens {cost!r} exceeds capacity {capacity!r}")
        return cost

    def available(self, now: float) -> float:
        """Return the tokens available at timestamp ``now``."""
        self._advance(now)
        return self._tokens

    def time_until(self, now: float, tokens: float = 1.0) -> float:
        """Seconds from ``now`` until ``tokens`` can be taken (``0.0`` if now)."""
        self._advance(now)
        cost = self._cost(tokens, self._capacity)
        if self._tokens >= cost:
            return 0.0
        return (cost - self._tokens) / self._refill_rate

    def try_acquire(self, now: float, tokens: float = 1.0) -> AcquireResult:
        """Take ``tokens`` at timestamp ``now`` when available.

        Returns an :class:`AcquireResult`; a denied request takes nothing.
        """
        self._advance(now)
        cost = self._cost(tokens, self._capacity)
        if self._tokens >= cost:
            self._tokens -= cost
            return AcquireResult(True, self._tokens, 0.0)
        retry_after = (cost - self._tokens) / self._refill_rate
        return AcquireResult(False, self._tokens, retry_after)
