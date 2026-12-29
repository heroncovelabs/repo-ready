"""Deterministic multi-key token bucket rate limiter (variant d29a-231).

Pure standard library.  Time is never read from a clock: every call takes an
explicit ``now`` (seconds, int or float, finite, non-decreasing per key), so
results are reproducible.

- :class:`BucketSpec` describes one bucket: ``capacity`` is the burst ceiling
  (maximum tokens ever held) and ``refill_per_second`` the steady refill rate.
- :class:`TokenBucketLimiter` keeps one bucket per key, created lazily full.
  Refill is ``tokens = min(capacity, tokens + elapsed * rate)``.
- :meth:`TokenBucketLimiter.acquire` spends ``cost`` tokens when available and
  otherwise reports how long to wait (``retry_after``) until enough tokens
  have accumulated.
- :func:`acquire_batch` applies request records (mappings with ``key``,
  ``cost`` and ``now``) in deterministic order ``(now, key, input index)``
  and returns decisions in input order.

Invalid arguments raise :class:`TypeError` for wrong types and
:class:`ValueError` for wrong values.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "BucketSpec",
    "Decision",
    "TokenBucketLimiter",
    "acquire_batch",
]

_REQUEST_KEYS = frozenset({"key", "cost", "now"})


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError("key must be a non-empty string")
    return value


@dataclass(frozen=True)
class BucketSpec:
    """Burst ceiling and refill rate of one bucket."""

    capacity: int
    refill_per_second: float

    def __post_init__(self) -> None:
        _check_int(self.capacity, "capacity", 1)
        rate = _check_number(self.refill_per_second, "refill_per_second")
        if rate <= 0:
            raise ValueError(f"refill_per_second must be > 0, got {rate}")


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire call."""

    key: str
    allowed: bool
    cost: int
    tokens_after: float
    retry_after: float


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


@dataclass
class TokenBucketLimiter:
    """Rate limiter with one token bucket per key.

    ``default`` applies to every key without an entry in ``overrides``.
    """

    default: BucketSpec
    overrides: Mapping[str, BucketSpec] = field(default_factory=dict)
    _buckets: dict[str, _Bucket] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.default, BucketSpec):
            raise TypeError("default must be a BucketSpec")
        if not isinstance(self.overrides, Mapping):
            raise TypeError("overrides must be a mapping of key to BucketSpec")
        checked: dict[str, BucketSpec] = {}
        for key, spec in self.overrides.items():
            _check_key(key)
            if not isinstance(spec, BucketSpec):
                raise TypeError(f"override for {key!r} must be a BucketSpec")
            checked[key] = spec
        self.overrides = checked

    def spec_for(self, key: str) -> BucketSpec:
        _check_key(key)
        return self.overrides.get(key, self.default)

    def _checked_spec(self, key: str, cost: object) -> BucketSpec:
        _check_key(key)
        _check_int(cost, "cost", 1)
        spec = self.spec_for(key)
        if cost > spec.capacity:
            raise ValueError(
                f"cost {cost} exceeds capacity {spec.capacity} of key {key!r}"
            )
        return spec

    def keys(self) -> list[str]:
        """Keys with a bucket, in sorted order."""
        return sorted(self._buckets)

    def _refilled(self, key: str, now: object) -> tuple[_Bucket, BucketSpec]:
        spec = self.spec_for(key)
        instant = _check_number(now, "now")
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(tokens=float(spec.capacity), updated_at=instant)
            self._buckets[key] = bucket
            return bucket, spec
        if instant < bucket.updated_at:
            raise ValueError(
                f"now must not move backwards for key {key!r}: "
                f"{instant} < {bucket.updated_at}"
            )
        elapsed = instant - bucket.updated_at
        bucket.tokens = min(
            float(spec.capacity), bucket.tokens + elapsed * spec.refill_per_second
        )
        bucket.updated_at = instant
        return bucket, spec

    def available(self, key: str, now: object) -> float:
        """Tokens available for ``key`` at ``now`` (refills the bucket)."""
        bucket, _ = self._refilled(key, now)
        return bucket.tokens

    def wait_time(self, key: str, cost: object, now: object) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available (0.0 if now)."""
        spec = self._checked_spec(key, cost)
        bucket, _ = self._refilled(key, now)
        return _wait(bucket.tokens, cost, spec)

    def acquire(self, key: str, cost: object, now: object) -> Decision:
        """Spend ``cost`` tokens if available; otherwise deny with ``retry_after``."""
        spec = self._checked_spec(key, cost)
        bucket, _ = self._refilled(key, now)
        if bucket.tokens >= cost:
            bucket.tokens -= cost
            return Decision(key, True, cost, bucket.tokens, 0.0)
        return Decision(
            key, False, cost, bucket.tokens, _wait(bucket.tokens, cost, spec)
        )


def _wait(tokens: float, cost: int, spec: BucketSpec) -> float:
    if tokens >= cost:
        return 0.0
    return (cost - tokens) / spec.refill_per_second


def acquire_batch(
    limiter: TokenBucketLimiter, requests: Iterable[Mapping[str, object]]
) -> list[Decision]:
    """Apply request records in deterministic order and return decisions in input order.

    Each record is a mapping with exactly the keys ``key``, ``cost`` and ``now``.
    Records are applied sorted by ``(now, key, input index)``.
    """
    if not isinstance(limiter, TokenBucketLimiter):
        raise TypeError("limiter must be a TokenBucketLimiter")
    if isinstance(requests, (str, bytes, Mapping)) or not isinstance(requests, Iterable):
        raise TypeError("requests must be an iterable of mappings")
    records: list[tuple[float, str, int, int]] = []
    for index, record in enumerate(requests):
        if not isinstance(record, Mapping):
            raise TypeError(f"request {index} must be a mapping")
        missing = _REQUEST_KEYS - set(record)
        if missing:
            raise ValueError(f"request {index} is missing {sorted(missing)}")
        extra = set(record) - _REQUEST_KEYS
        if extra:
            raise ValueError(
                f"request {index} has unexpected fields {sorted(map(repr, extra))}"
            )
        key = _check_key(record["key"])
        cost = _check_int(record["cost"], "cost", 1)
        instant = _check_number(record["now"], "now")
        records.append((instant, key, index, cost))
    records.sort(key=lambda item: (item[0], item[1], item[2]))
    decisions: dict[int, Decision] = {}
    for instant, key, index, cost in records:
        decisions[index] = limiter.acquire(key, cost, instant)
    return [decisions[i] for i in range(len(records))]
