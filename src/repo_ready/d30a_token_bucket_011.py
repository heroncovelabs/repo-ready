"""Deterministic, multi-key token-bucket rate limiting (variant d30a-011).

All arithmetic is performed with :class:`fractions.Fraction`.  In particular,
float inputs are converted from their decimal spelling, avoiding rounding at
refill-window boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import TypeAlias

Number: TypeAlias = int | float | Fraction


def _fraction(value: object, name: str, *, positive: bool = False) -> Fraction:
    """Validate and convert a supported numeric value without accepting bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise TypeError(f"{name} must be an int, float, or Fraction")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        result = Fraction(str(value))
    else:
        result = Fraction(value)
    if result < 0 or (positive and result == 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def _validate_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError("key must be a string")
    if not key.strip():
        raise ValueError("key must not be empty")
    return key


def _validate_tokens(tokens: object, capacity: int) -> int:
    if isinstance(tokens, bool) or not isinstance(tokens, int):
        raise TypeError("tokens must be an integer")
    if tokens <= 0:
        raise ValueError("tokens must be positive")
    if tokens > capacity:
        raise ValueError("tokens must not exceed burst capacity")
    return tokens


@dataclass(frozen=True, slots=True)
class BucketDecision:
    """Outcome of one request; durations and token balance are exact fractions."""

    key: str
    allowed: bool
    tokens_remaining: Fraction
    retry_after: Fraction
    time: Fraction

    @property
    def admitted(self) -> bool:
        """Alias for ``allowed``."""
        return self.allowed

    @property
    def remaining(self) -> Fraction:
        """Alias for ``tokens_remaining``."""
        return self.tokens_remaining


@dataclass(slots=True)
class _BucketState:
    tokens: Fraction
    updated_at: Fraction


class TokenBucketLimiter:
    """A deterministic token bucket per key, sharing one rate and burst ceiling.

    Buckets begin full.  ``now`` is an explicit, non-negative timestamp, so the
    limiter has no clock dependency.  Time may not move backwards for a given
    key. A denied request leaves the balance unchanged after applying refill;
    ``retry_after`` is the exact duration until that same request can succeed.
    """

    def __init__(self, rate: Number, burst: int) -> None:
        self.rate = _fraction(rate, "rate", positive=True)
        if isinstance(burst, bool) or not isinstance(burst, int):
            raise TypeError("burst must be an integer")
        if burst <= 0:
            raise ValueError("burst must be positive")
        self.burst = burst
        self._buckets: dict[str, _BucketState] = {}

    def consume(self, key: str, now: Number, tokens: int = 1) -> BucketDecision:
        """Request ``tokens`` from ``key`` at timestamp ``now``.

        The first request for a key starts with a full bucket. Requests larger
        than the configured burst are invalid because they can never succeed.
        """
        checked_key = _validate_key(key)
        checked_now = _fraction(now, "now")
        checked_tokens = _validate_tokens(tokens, self.burst)

        state = self._buckets.get(checked_key)
        if state is None:
            balance = Fraction(self.burst)
            updated_at = checked_now
        else:
            if checked_now < state.updated_at:
                raise ValueError("now must not precede the previous timestamp for key")
            balance = min(
                Fraction(self.burst),
                state.tokens + (checked_now - state.updated_at) * self.rate,
            )
            updated_at = checked_now

        if balance >= checked_tokens:
            balance -= checked_tokens
            decision = BucketDecision(checked_key, True, balance, Fraction(0), checked_now)
        else:
            wait = (Fraction(checked_tokens) - balance) / self.rate
            decision = BucketDecision(checked_key, False, balance, wait, checked_now)

        self._buckets[checked_key] = _BucketState(balance, updated_at)
        return decision

    def snapshot(self) -> dict[str, Fraction]:
        """Return current stored balances in deterministic key order."""
        return {key: self._buckets[key].tokens for key in sorted(self._buckets)}

    def clear(self, key: str | None = None) -> None:
        """Reset all buckets, or remove one validated key."""
        if key is None:
            self._buckets.clear()
            return
        self._buckets.pop(_validate_key(key), None)


# A short compatibility-friendly public class name.
TokenBucket = TokenBucketLimiter


def token_bucket(rate: Number, burst: int) -> TokenBucketLimiter:
    """Construct a multi-key token bucket limiter."""
    return TokenBucketLimiter(rate, burst)
