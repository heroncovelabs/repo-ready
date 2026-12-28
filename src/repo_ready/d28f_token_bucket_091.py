"""Deterministic multi-key token bucket rate limiter (variant d28f-091).

Pure standard library.  Each key owns an independent bucket described by a
:class:`BucketConfig`:

- ``capacity``: burst ceiling, the maximum number of tokens the bucket holds;
- ``refill_rate``: tokens added per second, must be positive.

Buckets start full.  Time is injected by the caller as a monotonically
non-decreasing number of seconds (``now``), so behaviour is fully
deterministic and testable.  Refill is continuous: elapsed time multiplied by
``refill_rate``, clamped to ``capacity``.

:meth:`TokenBucketLimiter.try_acquire` consumes tokens when enough are
available; :meth:`TokenBucketLimiter.wait_time` estimates the seconds until a
request of a given cost would succeed (``0.0`` when it already would).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from collections.abc import Mapping

__all__ = [
    "AcquireResult",
    "BucketConfig",
    "BucketState",
    "TokenBucketLimiter",
]


def _require_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return result


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate of one bucket."""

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
class BucketState:
    """Snapshot of one bucket at time ``updated_at``."""

    key: str
    tokens: float
    updated_at: float


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`TokenBucketLimiter.try_acquire`."""

    key: str
    allowed: bool
    cost: float
    remaining: float
    retry_after: float


@dataclass
class _Bucket:
    config: BucketConfig
    tokens: float
    updated_at: float


def _validate_key(key: object) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"key must be a non-empty string, got {key!r}")
    return key.strip()


def _validate_cost(cost: object, capacity: float | None = None) -> float:
    value = _require_number(cost, "cost")
    if value <= 0:
        raise ValueError(f"cost must be positive, got {cost!r}")
    if capacity is not None and value > capacity:
        raise ValueError(f"cost {cost!r} exceeds bucket capacity {capacity!r}")
    return value


def _validate_now(now: object) -> float:
    return _require_number(now, "now")


@dataclass
class TokenBucketLimiter:
    """Independent token buckets keyed by name, sharing a deterministic clock.

    ``default`` is applied to keys that have not been configured with
    :meth:`configure`; when it is ``None`` unknown keys are rejected.
    """

    default: BucketConfig | None = None
    _configs: dict[str, BucketConfig] = field(default_factory=dict)
    _buckets: dict[str, _Bucket] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.default is not None and not isinstance(self.default, BucketConfig):
            raise ValueError("default must be a BucketConfig or None")

    def configure(self, key: str, config: BucketConfig) -> None:
        """Set the configuration for ``key``; resets its bucket to full."""
        name = _validate_key(key)
        if not isinstance(config, BucketConfig):
            raise ValueError("config must be a BucketConfig")
        self._configs[name] = config
        self._buckets.pop(name, None)

    def _config_for(self, name: str) -> BucketConfig:
        config = self._configs.get(name, self.default)
        if config is None:
            raise KeyError(f"no bucket configured for key {name!r}")
        return config

    def _bucket(self, name: str, now: float) -> _Bucket:
        config = self._config_for(name)
        bucket = self._buckets.get(name)
        if bucket is None:
            bucket = _Bucket(config=config, tokens=config.capacity, updated_at=now)
            self._buckets[name] = bucket
            return bucket
        if now < bucket.updated_at:
            raise ValueError(
                f"now {now!r} is earlier than last update {bucket.updated_at!r} for {name!r}"
            )
        elapsed = now - bucket.updated_at
        bucket.tokens = min(
            bucket.config.capacity,
            bucket.tokens + elapsed * bucket.config.refill_rate,
        )
        bucket.updated_at = now
        return bucket

    def available(self, key: str, now: float) -> float:
        """Return the tokens available for ``key`` at ``now``."""
        name = _validate_key(key)
        return self._bucket(name, _validate_now(now)).tokens

    def state(self, key: str, now: float) -> BucketState:
        """Return a snapshot of the bucket for ``key`` at ``now``."""
        name = _validate_key(key)
        bucket = self._bucket(name, _validate_now(now))
        return BucketState(key=name, tokens=bucket.tokens, updated_at=bucket.updated_at)

    def wait_time(self, key: str, cost: float, now: float) -> float:
        """Seconds from ``now`` until a request of ``cost`` would be allowed.

        Returns ``0.0`` when the request is already affordable.  Raises
        :class:`ValueError` when ``cost`` exceeds the bucket capacity, since
        such a request can never succeed.
        """
        name = _validate_key(key)
        bucket = self._bucket(name, _validate_now(now))
        amount = _validate_cost(cost, bucket.config.capacity)
        deficit = amount - bucket.tokens
        if deficit <= 0:
            return 0.0
        return deficit / bucket.config.refill_rate

    def try_acquire(self, key: str, cost: float, now: float) -> AcquireResult:
        """Consume ``cost`` tokens for ``key`` if available at ``now``.

        A denied request consumes nothing and reports the ``retry_after``
        wait in seconds.
        """
        name = _validate_key(key)
        bucket = self._bucket(name, _validate_now(now))
        amount = _validate_cost(cost, bucket.config.capacity)
        if bucket.tokens >= amount:
            bucket.tokens -= amount
            return AcquireResult(
                key=name,
                allowed=True,
                cost=amount,
                remaining=bucket.tokens,
                retry_after=0.0,
            )
        retry_after = (amount - bucket.tokens) / bucket.config.refill_rate
        return AcquireResult(
            key=name,
            allowed=False,
            cost=amount,
            remaining=bucket.tokens,
            retry_after=retry_after,
        )

    def snapshot(self, now: float) -> list[BucketState]:
        """Return states of all known buckets at ``now``, sorted by key."""
        current = _validate_now(now)
        return [self.state(name, current) for name in sorted(self._buckets)]


def config_from_mapping(data: Mapping[str, object]) -> BucketConfig:
    """Build a :class:`BucketConfig` from a mapping with ``capacity`` and ``refill_rate``."""
    if not isinstance(data, Mapping):
        raise ValueError(f"bucket config must be a mapping, got {data!r}")
    missing = [k for k in ("capacity", "refill_rate") if k not in data]
    if missing:
        raise ValueError(f"bucket config missing fields: {', '.join(missing)}")
    return BucketConfig(capacity=data["capacity"], refill_rate=data["refill_rate"])  # type: ignore[arg-type]
