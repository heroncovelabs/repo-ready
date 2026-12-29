"""Deterministic multi-key token bucket rate limiter (variant d29a-031).

Pure standard library.  Each key owns a bucket that holds at most
``capacity`` tokens (the burst ceiling) and refills continuously at
``refill_per_second`` tokens per second.  A bucket starts full the first
time its key is seen.

Time is injected by the caller as a non-decreasing real ``now`` in seconds,
so the limiter never reads a clock.  Refill arithmetic uses exact
:class:`fractions.Fraction` values, so results do not depend on floating
point rounding order.

Validation rules:

- wrong types raise :class:`TypeError` (``bool`` is never accepted as a number);
- out-of-domain values raise :class:`ValueError` (non-finite floats, empty
  keys, non-positive capacities or rates, costs above capacity, clocks that
  run backwards, unknown record fields);
- :meth:`TokenBucketLimiter.acquire_batch` validates every record before it
  changes any state, so a malformed record leaves the limiter untouched.

Results of :meth:`TokenBucketLimiter.acquire_batch` follow input order;
:meth:`TokenBucketLimiter.snapshot` is sorted by key.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "AcquireResult",
    "BucketSpec",
    "BucketView",
    "TokenBucketLimiter",
]

_BATCH_FIELDS = frozenset({"key", "cost"})


def _require_number(name: str, value: object) -> Fraction:
    """Return ``value`` as an exact Fraction; reject bools and non-finite floats."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, not {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return Fraction(value)


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


def _require_key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, not {type(value).__name__}")
    if not value:
        raise ValueError("key must be a non-empty string")
    return value


@dataclass(frozen=True)
class BucketSpec:
    """Burst ceiling and refill rate for one bucket.

    ``capacity`` is an int of at least 1; ``refill_per_second`` is a finite,
    positive int or float.
    """

    capacity: int
    refill_per_second: float

    def __post_init__(self) -> None:
        capacity = _require_int("capacity", self.capacity)
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        rate = _require_number("refill_per_second", self.refill_per_second)
        if rate <= 0:
            raise ValueError("refill_per_second must be positive")


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquisition attempt.

    ``wait_seconds`` is ``0.0`` when allowed, otherwise the time until enough
    tokens would have refilled for the request (the tokens are not consumed).
    """

    key: str
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


@dataclass(frozen=True)
class BucketView:
    """Read-only view of one bucket at a given time."""

    key: str
    capacity: int
    refill_per_second: float
    tokens: float


class _Bucket:
    __slots__ = ("spec", "tokens", "updated")

    def __init__(self, spec: BucketSpec, now: Fraction) -> None:
        self.spec = spec
        self.tokens = Fraction(spec.capacity)
        self.updated = now

    def refilled(self, now: Fraction) -> Fraction:
        rate = Fraction(self.spec.refill_per_second)
        tokens = self.tokens + (now - self.updated) * rate
        return min(tokens, Fraction(self.spec.capacity))


def _to_float(name: str, value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the float range") from exc


class TokenBucketLimiter:
    """Rate limiter with one token bucket per key.

    ``default`` applies to every key without an entry in ``overrides``.
    ``now`` arguments must never decrease across calls on the same limiter.
    """

    def __init__(
        self,
        default: BucketSpec,
        overrides: Mapping[str, BucketSpec] | None = None,
    ) -> None:
        if not isinstance(default, BucketSpec):
            raise TypeError("default must be a BucketSpec")
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, Mapping):
            raise TypeError("overrides must be a mapping of key to BucketSpec")
        checked: dict[str, BucketSpec] = {}
        for key, spec in overrides.items():
            checked[_require_key(key)] = _check_spec(spec)
        self._default = default
        self._overrides = checked
        self._buckets: dict[str, _Bucket] = {}
        self._clock: Fraction | None = None

    # -- internal helpers -------------------------------------------------

    def _spec_for(self, key: str) -> BucketSpec:
        return self._overrides.get(key, self._default)

    def _check_clock(self, now: object) -> Fraction:
        value = _require_number("now", now)
        if self._clock is not None and value < self._clock:
            raise ValueError("now must not be earlier than a previous call")
        return value

    @staticmethod
    def _check_cost(cost: object, spec: BucketSpec) -> int:
        value = _require_int("cost", cost)
        if value < 1:
            raise ValueError("cost must be at least 1")
        if value > spec.capacity:
            raise ValueError(f"cost {value} exceeds capacity {spec.capacity}")
        return value

    def _current(self, key: str, now: Fraction) -> _Bucket:
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(self._spec_for(key), now)
            self._buckets[key] = bucket
        return bucket

    def _wait(self, tokens: Fraction, cost: int, spec: BucketSpec) -> float:
        if tokens >= cost:
            return 0.0
        seconds = (cost - tokens) / Fraction(spec.refill_per_second)
        return _to_float("wait_seconds", seconds)

    # -- public API -------------------------------------------------------

    def try_acquire(self, key: str, now: float, cost: int = 1) -> AcquireResult:
        """Consume ``cost`` tokens from ``key`` if available at time ``now``."""
        key = _require_key(key)
        clock = self._check_clock(now)
        spec = self._spec_for(key)
        cost = self._check_cost(cost, spec)
        return self._apply(key, clock, cost, spec)

    def _apply(self, key: str, clock: Fraction, cost: int, spec: BucketSpec) -> AcquireResult:
        bucket = self._current(key, clock)
        tokens = bucket.refilled(clock)
        allowed = tokens >= cost
        if allowed:
            tokens -= cost
        wait = self._wait(tokens, cost, spec) if not allowed else 0.0
        bucket.tokens = tokens
        bucket.updated = clock
        self._clock = clock
        return AcquireResult(
            key=key,
            allowed=allowed,
            tokens_remaining=_to_float("tokens", tokens),
            wait_seconds=wait,
        )

    def wait_time(self, key: str, now: float, cost: int = 1) -> float:
        """Seconds until ``cost`` tokens are available; ``0.0`` if already available.

        Does not consume tokens and does not move the limiter clock.
        """
        key = _require_key(key)
        clock = self._check_clock(now)
        spec = self._spec_for(key)
        cost = self._check_cost(cost, spec)
        bucket = self._buckets.get(key)
        tokens = (
            Fraction(spec.capacity)
            if bucket is None
            else bucket.refilled(clock)
        )
        return self._wait(tokens, cost, spec)

    def acquire_batch(
        self, requests: Iterable[Mapping[str, object]], now: float
    ) -> list[AcquireResult]:
        """Apply several requests at ``now`` in input order.

        Each record is a mapping with a required ``"key"`` and an optional
        ``"cost"`` (default 1).  All records are validated before any bucket
        is changed.
        """
        if isinstance(requests, (str, bytes, Mapping)) or not isinstance(requests, Iterable):
            raise TypeError("requests must be an iterable of mappings")
        clock = self._check_clock(now)
        parsed: list[tuple[str, int]] = []
        for index, record in enumerate(requests):
            if not isinstance(record, Mapping):
                raise TypeError(f"request {index} must be a mapping")
            unknown = set(record) - _BATCH_FIELDS
            if unknown:
                names = ", ".join(sorted(str(name) for name in unknown))
                raise ValueError(f"request {index} has unknown fields: {names}")
            if "key" not in record:
                raise ValueError(f"request {index} is missing 'key'")
            key = _require_key(record["key"])
            cost = self._check_cost(record.get("cost", 1), self._spec_for(key))
            parsed.append((key, cost))
        results = []
        for key, cost in parsed:
            spec = self._spec_for(key)
            results.append(self._apply(key, clock, cost, spec))
        return results

    def snapshot(self, now: float) -> list[BucketView]:
        """Views of every known bucket at ``now``, sorted by key."""
        clock = self._check_clock(now)
        views = []
        for key in sorted(self._buckets):
            bucket = self._buckets[key]
            tokens = bucket.refilled(clock)
            views.append(
                BucketView(
                    key=key,
                    capacity=bucket.spec.capacity,
                    refill_per_second=bucket.spec.refill_per_second,
                    tokens=_to_float("tokens", tokens),
                )
            )
        return views


def _check_spec(spec: object) -> BucketSpec:
    if not isinstance(spec, BucketSpec):
        raise TypeError("override values must be BucketSpec instances")
    return spec
