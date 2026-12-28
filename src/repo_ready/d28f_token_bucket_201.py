"""Deterministic multi-key token bucket rate limiter (variant d28f-201).

Pure standard library.  Each key owns an independent bucket holding at most
``capacity`` tokens (the burst ceiling).  Tokens refill continuously at
``refill_rate`` tokens per second of the injected clock, never exceeding the
capacity.  Time is always passed in explicitly (``now`` in seconds), so the
behaviour is fully deterministic.

- :meth:`TokenBucketLimiter.try_acquire` consumes ``cost`` tokens when enough
  are available and reports whether the request was allowed.
- :meth:`TokenBucketLimiter.wait_time` estimates the seconds until ``cost``
  tokens will be available (``0.0`` when they already are).
- :meth:`TokenBucketLimiter.available` reports the refilled token count.

Clock values must be non-decreasing per key; going backwards raises
:class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "BucketConfig",
    "AcquireResult",
    "TokenBucketLimiter",
]


def _require_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {value!r}")
    result = float(value)
    if math.isnan(result) or math.isinf(result):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return result


@dataclass(frozen=True)
class BucketConfig:
    """Limits for one bucket: burst ``capacity`` and ``refill_rate`` per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        capacity = _require_number(self.capacity, "capacity")
        refill_rate = _require_number(self.refill_rate, "refill_rate")
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {self.capacity!r}")
        if refill_rate <= 0:
            raise ValueError(f"refill_rate must be positive, got {self.refill_rate!r}")
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "refill_rate", refill_rate)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``allowed`` is whether the tokens were consumed; ``remaining`` is the token
    count left after the attempt; ``wait_seconds`` is ``0.0`` when allowed and
    otherwise the estimated time until the request would succeed.
    """

    key: str
    allowed: bool
    remaining: float
    wait_seconds: float


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


@dataclass
class TokenBucketLimiter:
    """Rate limiter keeping one bucket per key, all sharing one config.

    Buckets are created full on first use, so a new key may burst up to
    ``capacity`` immediately.
    """

    config: BucketConfig
    _buckets: dict[str, _Bucket] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, BucketConfig):
            raise ValueError("config must be a BucketConfig")

    # -- validation helpers -------------------------------------------------

    @staticmethod
    def _check_key(key: object) -> str:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"key must be a non-empty string, got {key!r}")
        return key

    @staticmethod
    def _check_cost(cost: object, capacity: float) -> float:
        value = _require_number(cost, "cost")
        if value <= 0:
            raise ValueError(f"cost must be positive, got {cost!r}")
        if value > capacity:
            raise ValueError(
                f"cost {cost!r} exceeds bucket capacity {capacity!r}"
            )
        return value

    @staticmethod
    def _check_now(now: object) -> float:
        return _require_number(now, "now")

    # -- internals ----------------------------------------------------------

    def _refilled(self, key: str, now: float) -> _Bucket:
        """Return the bucket for ``key`` refilled up to ``now`` (created if new)."""
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(tokens=self.config.capacity, updated_at=now)
            self._buckets[key] = bucket
            return bucket
        if now < bucket.updated_at:
            raise ValueError(
                f"now {now!r} is earlier than last update {bucket.updated_at!r} for key {key!r}"
            )
        elapsed = now - bucket.updated_at
        bucket.tokens = min(
            self.config.capacity,
            bucket.tokens + elapsed * self.config.refill_rate,
        )
        bucket.updated_at = now
        return bucket

    # -- public API ---------------------------------------------------------

    def available(self, key: str, now: float) -> float:
        """Return the tokens available for ``key`` at time ``now``."""
        key = self._check_key(key)
        now = self._check_now(now)
        return self._refilled(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available for ``key``.

        Returns ``0.0`` when the tokens are already available.
        """
        key = self._check_key(key)
        now = self._check_now(now)
        cost = self._check_cost(cost, self.config.capacity)
        tokens = self._refilled(key, now).tokens
        if tokens >= cost:
            return 0.0
        return (cost - tokens) / self.config.refill_rate

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> AcquireResult:
        """Consume ``cost`` tokens for ``key`` if available at time ``now``."""
        key = self._check_key(key)
        now = self._check_now(now)
        cost = self._check_cost(cost, self.config.capacity)
        bucket = self._refilled(key, now)
        if bucket.tokens >= cost:
            bucket.tokens -= cost
            return AcquireResult(key=key, allowed=True, remaining=bucket.tokens, wait_seconds=0.0)
        wait = (cost - bucket.tokens) / self.config.refill_rate
        return AcquireResult(key=key, allowed=False, remaining=bucket.tokens, wait_seconds=wait)

    def snapshot(self) -> Mapping[str, float]:
        """Return the stored token counts per key, sorted by key."""
        return {key: self._buckets[key].tokens for key in sorted(self._buckets)}
