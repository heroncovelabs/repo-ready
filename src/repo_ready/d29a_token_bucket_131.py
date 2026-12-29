"""Deterministic multi-key token bucket rate limiter (variant d29a-131).

Pure standard library.  Every key owns an independent bucket that holds at
most ``capacity`` tokens (the burst ceiling) and refills at
``refill_tokens`` tokens per ``refill_period_ms`` milliseconds.  Refill is
computed with exact :class:`fractions.Fraction` arithmetic, so results never
depend on floating point rounding and never drift over long runs.

Time is an explicit integer ``now_ms`` supplied by the caller; the module
never reads a clock.  Time must not move backwards across calls to a
:class:`TokenBucketLimiter`.

Public API:

- :class:`BucketSpec`: validated bucket parameters.
- :class:`TokenBucketLimiter`: ``try_acquire``, ``wait_time_ms``,
  ``available``, ``snapshot``.
- :func:`replay_requests`: run a batch of request records in a deterministic
  order (by ``at_ms``, then ``key``, then input position).

Invalid arguments raise :class:`TypeError` for a wrong type and
:class:`ValueError` for a wrong value.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "AcquireResult",
    "BucketSpec",
    "BucketState",
    "ReplayResult",
    "TokenBucketLimiter",
    "replay_requests",
]

_REPLAY_FIELDS = frozenset({"key", "at_ms", "cost"})


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError("key must be a non-empty str")
    return value


@dataclass(frozen=True)
class BucketSpec:
    """Parameters of one bucket.

    - ``capacity``: burst ceiling in tokens, >= 1.
    - ``refill_tokens``: tokens added per refill period, >= 1.
    - ``refill_period_ms``: length of the refill period in milliseconds, >= 1.
    """

    capacity: int
    refill_tokens: int
    refill_period_ms: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_tokens", self.refill_tokens, 1)
        _check_int("refill_period_ms", self.refill_period_ms, 1)

    @property
    def rate(self) -> Fraction:
        """Exact refill rate in tokens per millisecond."""
        return Fraction(self.refill_tokens, self.refill_period_ms)


@dataclass(frozen=True)
class BucketState:
    """Read-only view of one key: whole tokens available at ``updated_at_ms``."""

    key: str
    tokens: int
    updated_at_ms: int


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`TokenBucketLimiter.try_acquire`.

    ``retry_after_ms`` is 0 when allowed, otherwise the milliseconds until
    the requested cost would be available.
    """

    key: str
    allowed: bool
    remaining: int
    retry_after_ms: int


@dataclass(frozen=True)
class ReplayResult:
    """Outcome of one request record in :func:`replay_requests`."""

    index: int
    key: str
    at_ms: int
    cost: int
    allowed: bool
    remaining: int
    retry_after_ms: int


@dataclass
class _Bucket:
    spec: BucketSpec
    tokens: Fraction
    updated_at_ms: int


class TokenBucketLimiter:
    """Independent token buckets keyed by string, with burst ceilings.

    ``spec`` applies to every key unless ``overrides`` maps that key to its
    own :class:`BucketSpec`.  A key's bucket starts full the first time it is
    seen.
    """

    def __init__(
        self,
        spec: BucketSpec,
        overrides: Mapping[str, BucketSpec] | None = None,
    ) -> None:
        if not isinstance(spec, BucketSpec):
            raise TypeError(
                f"spec must be a BucketSpec, got {type(spec).__name__}"
            )
        if overrides is None:
            overrides = {}
        elif not isinstance(overrides, Mapping):
            raise TypeError(
                f"overrides must be a Mapping or None, got "
                f"{type(overrides).__name__}"
            )
        checked: dict[str, BucketSpec] = {}
        for key, override in overrides.items():
            checked[_check_key(key)] = _check_spec(override)
        self._default = spec
        self._overrides = checked
        self._buckets: dict[str, _Bucket] = {}
        self._clock: int | None = None

    def _now(self, now_ms: object) -> int:
        now = _check_int("now_ms", now_ms, 0)
        if self._clock is not None and now < self._clock:
            raise ValueError(
                f"now_ms must not go backwards: {now} < {self._clock}"
            )
        return now

    def _spec_for(self, key: str) -> BucketSpec:
        return self._overrides.get(key, self._default)

    def _refilled(self, key: str, now: int) -> Fraction:
        """Token level of ``key`` at ``now`` without mutating state."""
        spec = self._spec_for(key)
        bucket = self._buckets.get(key)
        if bucket is None:
            return Fraction(spec.capacity)
        projected = bucket.tokens + (now - bucket.updated_at_ms) * spec.rate
        return min(Fraction(spec.capacity), projected)

    def _cost(self, key: str, cost: object) -> int:
        spec = self._spec_for(key)
        value = _check_int("cost", cost, 1)
        if value > spec.capacity:
            raise ValueError(
                f"cost {value} exceeds burst capacity {spec.capacity} "
                f"for key {key!r}"
            )
        return value

    def try_acquire(self, key: object, now_ms: object, cost: object = 1) -> AcquireResult:
        """Take ``cost`` tokens from ``key`` at ``now_ms`` if available."""
        k = _check_key(key)
        now = self._now(now_ms)
        need = self._cost(k, cost)
        level = self._refilled(k, now)
        spec = self._spec_for(k)
        self._clock = now
        allowed = level >= need
        if allowed:
            level -= need
        self._buckets[k] = _Bucket(spec=spec, tokens=level, updated_at_ms=now)
        retry = 0 if allowed else self._wait_from_level(spec, level, need)
        return AcquireResult(
            key=k,
            allowed=allowed,
            remaining=math.floor(level),
            retry_after_ms=retry,
        )

    def wait_time_ms(self, key: object, now_ms: object, cost: object = 1) -> int:
        """Milliseconds from ``now_ms`` until ``cost`` tokens are available.

        Does not change state.  Returns 0 when the cost is available now.
        """
        k = _check_key(key)
        now = self._now(now_ms)
        need = self._cost(k, cost)
        level = self._refilled(k, now)
        return self._wait_from_level(self._spec_for(k), level, need)

    @staticmethod
    def _wait_from_level(spec: BucketSpec, level: Fraction, need: int) -> int:
        if level >= need:
            return 0
        missing = Fraction(need) - level
        return math.ceil(missing / spec.rate)

    def available(self, key: object, now_ms: object) -> int:
        """Whole tokens ``key`` would hold at ``now_ms``.  Does not change state."""
        k = _check_key(key)
        now = self._now(now_ms)
        return math.floor(self._refilled(k, now))

    def snapshot(self) -> tuple[BucketState, ...]:
        """State of every seen key, sorted by key."""
        return tuple(
            BucketState(
                key=k,
                tokens=math.floor(self._buckets[k].tokens),
                updated_at_ms=self._buckets[k].updated_at_ms,
            )
            for k in sorted(self._buckets)
        )


def _check_spec(value: object) -> BucketSpec:
    if not isinstance(value, BucketSpec):
        raise TypeError(f"override must be a BucketSpec, got {type(value).__name__}")
    return value


def _parse_request(index: int, record: Any) -> tuple[str, int, int]:
    if not isinstance(record, Mapping):
        raise TypeError(
            f"record {index} must be a Mapping, got {type(record).__name__}"
        )
    unknown = set(record) - _REPLAY_FIELDS
    if unknown:
        raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
    missing = {"key", "at_ms"} - set(record)
    if missing:
        raise ValueError(f"record {index} is missing fields: {sorted(missing)}")
    key = _check_key(record["key"])
    at_ms = _check_int("at_ms", record["at_ms"], 0)
    cost = _check_int("cost", record.get("cost", 1), 1)
    return key, at_ms, cost


def replay_requests(
    records: Iterable[Mapping[str, Any]],
    spec: BucketSpec,
    overrides: Mapping[str, BucketSpec] | None = None,
) -> tuple[ReplayResult, ...]:
    """Run request records through a fresh limiter in deterministic order.

    Each record is a mapping with ``key`` and ``at_ms`` and an optional
    ``cost`` (default 1).  All records are validated before any is applied.
    They are processed sorted by ``(at_ms, key, input position)``, and the
    results come back in that processing order.  An empty input gives ``()``.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    parsed = [_parse_request(i, r) for i, r in enumerate(records)]
    order = sorted(range(len(parsed)), key=lambda i: (parsed[i][1], parsed[i][0], i))
    limiter = TokenBucketLimiter(spec, overrides)
    results: list[ReplayResult] = []
    for i in order:
        key, at_ms, cost = parsed[i]
        r = limiter.try_acquire(key, at_ms, cost)
        results.append(
            ReplayResult(
                index=i,
                key=key,
                at_ms=at_ms,
                cost=cost,
                allowed=r.allowed,
                remaining=r.remaining,
                retry_after_ms=r.retry_after_ms,
            )
        )
    return tuple(results)
