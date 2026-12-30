"""Deterministic multi-key token bucket rate limiter (variant d30a-031).

Pure standard library.  Every key owns a bucket that holds at most
``capacity`` tokens (the burst ceiling).  Buckets start full and refill at
``refill_tokens`` tokens every ``refill_period_ms`` milliseconds.  Time is an
injected integer millisecond clock, so results never depend on wall time.

Token arithmetic uses :class:`fractions.Fraction`, so refill is exact and no
floating point rounding can change a decision.

- :class:`BucketConfig` describes one bucket's limits.
- :class:`TokenBucketLimiter` tracks many keys and answers
  :meth:`TokenBucketLimiter.try_acquire`, :meth:`TokenBucketLimiter.available`
  and :meth:`TokenBucketLimiter.wait_time_ms`.
- :func:`parse_bucket_overrides` validates per-key configuration records.

Invalid arguments raise ``TypeError`` (wrong type) or ``ValueError`` (wrong
value).  Invalid input never changes limiter state.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "AcquireResult",
    "BucketConfig",
    "BucketSnapshot",
    "TokenBucketLimiter",
    "parse_bucket_overrides",
]


def _check_int(value: object, name: str, *, minimum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> str:
    if type(key) is not str:
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Limits of one bucket.

    ``capacity`` is the burst ceiling: the most tokens a bucket can hold and
    the largest single ``cost`` that can ever be granted.  The bucket gains
    ``refill_tokens`` tokens per ``refill_period_ms`` milliseconds.
    """

    capacity: int
    refill_tokens: int
    refill_period_ms: int

    def __post_init__(self) -> None:
        _check_int(self.capacity, "capacity", minimum=1)
        _check_int(self.refill_tokens, "refill_tokens", minimum=1)
        _check_int(self.refill_period_ms, "refill_period_ms", minimum=1)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one :meth:`TokenBucketLimiter.try_acquire` call.

    ``remaining`` is the whole number of tokens left after the call.
    ``retry_after_ms`` is ``0`` when allowed, otherwise the ceiling of the
    milliseconds until the request would be granted.
    """

    key: str
    allowed: bool
    cost: int
    remaining: int
    retry_after_ms: int


@dataclass(frozen=True)
class BucketSnapshot:
    """Whole tokens available for ``key`` at ``now_ms``, without consuming."""

    key: str
    available: int
    capacity: int


@dataclass
class _Bucket:
    config: BucketConfig
    tokens: Fraction
    updated_ms: int


@dataclass
class TokenBucketLimiter:
    """Rate limiter over many keys sharing one default configuration.

    ``overrides`` maps specific keys to their own :class:`BucketConfig`.
    Keys are created lazily on first use and start with a full bucket at the
    time of that first use.
    """

    default: BucketConfig
    overrides: Mapping[str, BucketConfig] = field(default_factory=dict)
    _buckets: dict[str, _Bucket] = field(default_factory=dict, init=False, repr=False)
    _last_ms: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        if not isinstance(self.overrides, Mapping):
            raise TypeError("overrides must be a mapping of key to BucketConfig")
        checked: dict[str, BucketConfig] = {}
        for key, config in self.overrides.items():
            _check_key(key)
            if not isinstance(config, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig")
            checked[key] = config
        self.overrides = checked

    def keys(self) -> tuple[str, ...]:
        """Keys that have state, in sorted order."""
        return tuple(sorted(self._buckets))

    def config_for(self, key: str) -> BucketConfig:
        """Effective configuration of ``key``."""
        _check_key(key)
        return self.overrides.get(key, self.default)

    def try_acquire(self, key: str, now_ms: int, cost: int = 1) -> AcquireResult:
        """Take ``cost`` tokens for ``key`` at ``now_ms`` if available."""
        _check_key(key)
        now = self._check_time(now_ms)
        config = self.config_for(key)
        _check_int(cost, "cost", minimum=1)
        if cost > config.capacity:
            raise ValueError(
                f"cost {cost} exceeds burst capacity {config.capacity} for {key!r}"
            )
        bucket = self._refilled(key, config, now)
        if bucket.tokens >= cost:
            bucket.tokens -= cost
            allowed = True
            retry = 0
        else:
            allowed = False
            retry = self._wait_ms(bucket.tokens, cost, config)
        return AcquireResult(
            key=key,
            allowed=allowed,
            cost=cost,
            remaining=math.floor(bucket.tokens),
            retry_after_ms=retry,
        )

    def available(self, key: str, now_ms: int) -> BucketSnapshot:
        """Whole tokens ``key`` would have at ``now_ms``; no state change."""
        _check_key(key)
        now = self._check_time(now_ms)
        config = self.config_for(key)
        tokens = self._projected(key, config, now)
        return BucketSnapshot(key=key, available=math.floor(tokens), capacity=config.capacity)

    def wait_time_ms(self, key: str, now_ms: int, cost: int = 1) -> int:
        """Milliseconds from ``now_ms`` until ``cost`` tokens are granted.

        Returns ``0`` when the request would be allowed now.  Does not consume
        tokens.  The estimate is the exact ceiling of the refill time.
        """
        _check_key(key)
        now = self._check_time(now_ms)
        config = self.config_for(key)
        _check_int(cost, "cost", minimum=1)
        if cost > config.capacity:
            raise ValueError(
                f"cost {cost} exceeds burst capacity {config.capacity} for {key!r}"
            )
        tokens = self._projected(key, config, now)
        return self._wait_ms(tokens, cost, config)

    def _check_time(self, now_ms: object) -> int:
        now = _check_int(now_ms, "now_ms", minimum=0)
        if self._last_ms is not None and now < self._last_ms:
            raise ValueError(
                f"now_ms must not go backwards: {now} < {self._last_ms}"
            )
        return now

    @staticmethod
    def _wait_ms(tokens: Fraction, cost: int, config: BucketConfig) -> int:
        deficit = cost - tokens
        if deficit <= 0:
            return 0
        needed = deficit * config.refill_period_ms / config.refill_tokens
        return math.ceil(needed)

    @staticmethod
    def _project(tokens: Fraction, updated_ms: int, now: int, config: BucketConfig) -> Fraction:
        gained = Fraction((now - updated_ms) * config.refill_tokens, config.refill_period_ms)
        return min(Fraction(config.capacity), tokens + gained)

    def _projected(self, key: str, config: BucketConfig, now: int) -> Fraction:
        bucket = self._buckets.get(key)
        if bucket is None:
            return Fraction(config.capacity)
        return self._project(bucket.tokens, bucket.updated_ms, now, config)

    def _refilled(self, key: str, config: BucketConfig, now: int) -> _Bucket:
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(config=config, tokens=Fraction(config.capacity), updated_ms=now)
            self._buckets[key] = bucket
        else:
            bucket.tokens = self._project(bucket.tokens, bucket.updated_ms, now, config)
            bucket.updated_ms = now
            bucket.config = config
        self._last_ms = now
        return bucket


def parse_bucket_overrides(records: Iterable[Mapping[str, object]]) -> dict[str, BucketConfig]:
    """Validate per-key records into a ``{key: BucketConfig}`` mapping.

    Each record must be a mapping with exactly the keys ``key``,
    ``capacity``, ``refill_tokens`` and ``refill_period_ms``.  Duplicate keys
    are rejected.  Output is independent of input order.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    required = {"key", "capacity", "refill_tokens", "refill_period_ms"}
    result: dict[str, BucketConfig] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        fields = set(record)
        if fields != required:
            missing = sorted(required - fields)
            extra = sorted(str(name) for name in fields - required)
            raise ValueError(f"record {index} has missing fields {missing} or unknown fields {extra}")
        key = _check_key(record["key"])
        if key in result:
            raise ValueError(f"duplicate key {key!r} in record {index}")
        result[key] = BucketConfig(
            capacity=record["capacity"],  # type: ignore[arg-type]
            refill_tokens=record["refill_tokens"],  # type: ignore[arg-type]
            refill_period_ms=record["refill_period_ms"],  # type: ignore[arg-type]
        )
    return dict(sorted(result.items()))
