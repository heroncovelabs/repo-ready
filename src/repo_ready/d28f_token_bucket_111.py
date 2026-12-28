"""Deterministic multi-key token bucket rate limiter (variant d28f-111).

Pure standard library.  Each key owns a bucket holding at most ``burst``
tokens (the burst ceiling).  Tokens refill continuously at ``rate`` tokens per
second of the injected clock; the clock is a plain number of seconds supplied
by the caller, so behaviour is fully deterministic.

- :meth:`TokenBucketLimiter.acquire` takes ``cost`` tokens for a key if they
  are available and returns an :class:`AcquireResult`.
- :meth:`TokenBucketLimiter.wait_time` estimates how many seconds until
  ``cost`` tokens will be available for a key (``0.0`` when already available).
- Tokens never exceed ``burst`` and never go negative.

Times must be non-decreasing across calls for a given limiter; a clock that
moves backwards raises :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Hashable
from dataclasses import dataclass

__all__ = [
    "AcquireResult",
    "BucketState",
    "TokenBucketLimiter",
]


def _require_positive_finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} must be a positive finite number, got {value!r}")
    return number


def _require_time(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be a finite non-negative number, got {value!r}")
    return number


def _require_cost(value: object, burst: float) -> float:
    cost = _require_positive_finite(value, "cost")
    if cost > burst:
        raise ValueError(f"cost {value!r} exceeds burst ceiling {burst!r}")
    return cost


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of an :meth:`TokenBucketLimiter.acquire` call."""

    key: Hashable
    allowed: bool
    remaining: float
    retry_after: float


@dataclass(frozen=True)
class BucketState:
    """Snapshot of one key's bucket at a given time."""

    key: Hashable
    tokens: float
    burst: float
    rate: float
    updated_at: float


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class TokenBucketLimiter:
    """Multi-key token bucket with a shared rate and burst ceiling.

    Every key starts full (``burst`` tokens).  ``rate`` is tokens per second
    and ``burst`` is the maximum number of tokens a bucket can hold.
    """

    def __init__(self, rate: float, burst: float) -> None:
        self._rate = _require_positive_finite(rate, "rate")
        self._burst = _require_positive_finite(burst, "burst")
        self._buckets: dict[Hashable, _Bucket] = {}
        self._clock: float | None = None

    @property
    def rate(self) -> float:
        return self._rate

    @property
    def burst(self) -> float:
        return self._burst

    def _check_key(self, key: object) -> Hashable:
        if key is None:
            raise ValueError("key must not be None")
        if not isinstance(key, Hashable):
            raise ValueError(f"key must be hashable, got {key!r}")
        return key

    def _advance_clock(self, now: object) -> float:
        time = _require_time(now, "now")
        if self._clock is not None and time < self._clock:
            raise ValueError(
                f"now {time!r} is earlier than the last observed time {self._clock!r}"
            )
        self._clock = time
        return time

    def _refilled(self, key: Hashable, now: float) -> _Bucket:
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(tokens=self._burst, updated_at=now)
            self._buckets[key] = bucket
            return bucket
        elapsed = now - bucket.updated_at
        if elapsed > 0:
            bucket.tokens = min(self._burst, bucket.tokens + elapsed * self._rate)
            bucket.updated_at = now
        return bucket

    def acquire(self, key: Hashable, now: float, cost: float = 1.0) -> AcquireResult:
        """Take ``cost`` tokens for ``key`` at time ``now`` if available.

        When the bucket lacks tokens nothing is taken and ``retry_after``
        reports the seconds until ``cost`` tokens will be available.
        """
        checked_key = self._check_key(key)
        time = self._advance_clock(now)
        amount = _require_cost(cost, self._burst)
        bucket = self._refilled(checked_key, time)
        if bucket.tokens + 1e-12 >= amount:
            bucket.tokens = max(0.0, bucket.tokens - amount)
            return AcquireResult(
                key=checked_key,
                allowed=True,
                remaining=bucket.tokens,
                retry_after=0.0,
            )
        return AcquireResult(
            key=checked_key,
            allowed=False,
            remaining=bucket.tokens,
            retry_after=(amount - bucket.tokens) / self._rate,
        )

    def wait_time(self, key: Hashable, now: float, cost: float = 1.0) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available for ``key``.

        Returns ``0.0`` when the tokens are already available.  Does not
        consume tokens.
        """
        checked_key = self._check_key(key)
        time = self._advance_clock(now)
        amount = _require_cost(cost, self._burst)
        bucket = self._refilled(checked_key, time)
        if bucket.tokens + 1e-12 >= amount:
            return 0.0
        return (amount - bucket.tokens) / self._rate

    def state(self, key: Hashable, now: float) -> BucketState:
        """Return the refilled snapshot of ``key`` at time ``now``."""
        checked_key = self._check_key(key)
        time = self._advance_clock(now)
        bucket = self._refilled(checked_key, time)
        return BucketState(
            key=checked_key,
            tokens=bucket.tokens,
            burst=self._burst,
            rate=self._rate,
            updated_at=bucket.updated_at,
        )

    def keys(self) -> tuple[Hashable, ...]:
        """Tracked keys in deterministic (string-representation) order."""
        return tuple(sorted(self._buckets, key=lambda k: (type(k).__name__, repr(k))))
