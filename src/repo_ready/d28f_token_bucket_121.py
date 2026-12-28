"""Deterministic multi-key token bucket rate limiter (variant d28f-121).

Pure standard library.  Time is injected as a float number of seconds
(``now``) so behaviour is fully deterministic and testable; the module never
reads the wall clock.

Each key owns a :class:`BucketState` holding a current token count, the
burst ceiling (``capacity``) and the refill ``rate`` in tokens per second.
Refill is continuous: elapsed time since the last update adds
``elapsed * rate`` tokens, capped at ``capacity``.

Public API:

- :class:`BucketConfig` - validated ``capacity`` and ``rate``.
- :class:`BucketState` - immutable snapshot of one key's bucket.
- :class:`TokenBucketLimiter` - multi-key limiter with :meth:`try_acquire`,
  :meth:`wait_time` and :meth:`snapshot`.

Time must never move backwards for a key; a ``now`` earlier than the last
observed time raises :class:`ValueError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

__all__ = [
    "AcquireResult",
    "BucketConfig",
    "BucketState",
    "TokenBucketLimiter",
]


def _require_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    result = float(value)
    if math.isnan(result) or math.isinf(result):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return result


def _require_key(key: object) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"key must be a non-empty string, got {key!r}")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate of a bucket.

    ``capacity`` is the maximum number of tokens (must be > 0).
    ``rate`` is the refill speed in tokens per second (must be > 0).
    """

    capacity: float
    rate: float

    def __post_init__(self) -> None:
        capacity = _require_number(self.capacity, "capacity")
        rate = _require_number(self.rate, "rate")
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {self.capacity!r}")
        if rate <= 0:
            raise ValueError(f"rate must be positive, got {self.rate!r}")
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "rate", rate)


@dataclass(frozen=True)
class BucketState:
    """Immutable snapshot of one key's bucket at time ``updated_at``."""

    key: str
    tokens: float
    capacity: float
    rate: float
    updated_at: float


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`TokenBucketLimiter.try_acquire`.

    ``allowed`` is True when the tokens were consumed.  ``wait_seconds`` is
    0.0 when allowed, otherwise the seconds until enough tokens will have
    refilled for the request.  ``remaining`` is the token count after the
    call.
    """

    key: str
    allowed: bool
    remaining: float
    wait_seconds: float


class _Bucket:
    __slots__ = ("config", "tokens", "updated_at")

    def __init__(self, config: BucketConfig, now: float) -> None:
        self.config = config
        self.tokens = config.capacity
        self.updated_at = now

    def refill(self, now: float) -> None:
        if now < self.updated_at:
            raise ValueError(
                f"time moved backwards: now={now!r} < last={self.updated_at!r}"
            )
        elapsed = now - self.updated_at
        if elapsed > 0:
            self.tokens = min(
                self.config.capacity, self.tokens + elapsed * self.config.rate
            )
        self.updated_at = now


class TokenBucketLimiter:
    """Rate limiter holding an independent token bucket per key.

    Keys are created lazily on first use with the limiter's default
    :class:`BucketConfig`, or with an explicit config via :meth:`configure`.
    """

    def __init__(self, default: BucketConfig) -> None:
        if not isinstance(default, BucketConfig):
            raise ValueError(f"default must be a BucketConfig, got {default!r}")
        self._default: Final[BucketConfig] = default
        self._configs: dict[str, BucketConfig] = {}
        self._buckets: dict[str, _Bucket] = {}

    def configure(self, key: str, config: BucketConfig) -> None:
        """Set a per-key config; must be called before the key is used."""
        key = _require_key(key)
        if not isinstance(config, BucketConfig):
            raise ValueError(f"config must be a BucketConfig, got {config!r}")
        if key in self._buckets:
            raise ValueError(f"key {key!r} is already in use")
        self._configs[key] = config

    def _bucket(self, key: str, now: float) -> _Bucket:
        bucket = self._buckets.get(key)
        if bucket is None:
            config = self._configs.get(key, self._default)
            bucket = _Bucket(config, now)
            self._buckets[key] = bucket
        return bucket

    @staticmethod
    def _validate_cost(cost: object) -> float:
        value = _require_number(cost, "cost")
        if value <= 0:
            raise ValueError(f"cost must be positive, got {cost!r}")
        return value

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> AcquireResult:
        """Consume ``cost`` tokens for ``key`` at time ``now`` if available.

        Returns an :class:`AcquireResult`.  A cost larger than the bucket's
        capacity can never be satisfied and raises :class:`ValueError`.
        """
        key = _require_key(key)
        now = _require_number(now, "now")
        cost = self._validate_cost(cost)
        bucket = self._bucket(key, now)
        if cost > bucket.config.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds capacity {bucket.config.capacity!r} for {key!r}"
            )
        bucket.refill(now)
        if bucket.tokens + 1e-12 >= cost:
            bucket.tokens = max(0.0, bucket.tokens - cost)
            return AcquireResult(key, True, bucket.tokens, 0.0)
        wait = (cost - bucket.tokens) / bucket.config.rate
        return AcquireResult(key, False, bucket.tokens, wait)

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available (0.0 if now)."""
        key = _require_key(key)
        now = _require_number(now, "now")
        cost = self._validate_cost(cost)
        bucket = self._bucket(key, now)
        if cost > bucket.config.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds capacity {bucket.config.capacity!r} for {key!r}"
            )
        bucket.refill(now)
        if bucket.tokens + 1e-12 >= cost:
            return 0.0
        return (cost - bucket.tokens) / bucket.config.rate

    def snapshot(self, key: str, now: float) -> BucketState:
        """Return the bucket state of ``key`` refilled up to ``now``."""
        key = _require_key(key)
        now = _require_number(now, "now")
        bucket = self._bucket(key, now)
        bucket.refill(now)
        return BucketState(
            key=key,
            tokens=bucket.tokens,
            capacity=bucket.config.capacity,
            rate=bucket.config.rate,
            updated_at=bucket.updated_at,
        )

    def keys(self) -> list[str]:
        """Keys with a live bucket, in sorted order."""
        return sorted(self._buckets)
