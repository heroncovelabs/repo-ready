"""Deterministic multi-key token bucket rate limiter with burst ceilings.

Pure standard library.  A :class:`TokenBucketLimiter` holds one bucket per
key.  Each bucket is described by a :class:`BucketSpec`:

- ``key``: non-empty string identifying the bucket;
- ``capacity``: burst ceiling, the most tokens the bucket can hold (int >= 1);
- ``refill_per_second``: tokens added per second (finite number > 0).

A new bucket starts full.  Time is never read from a clock: every call takes an
explicit ``now`` in seconds, so results depend only on the inputs.  Refill is
computed with exact :class:`fractions.Fraction` arithmetic, capped at
``capacity``.  Time must not move backwards for a given key.

:meth:`TokenBucketLimiter.try_acquire` consumes ``cost`` tokens when available
and otherwise leaves the bucket untouched and reports how long to wait.
:meth:`TokenBucketLimiter.wait_time` gives the same estimate without consuming.

Invalid arguments raise :class:`TypeError` (wrong type) or :class:`ValueError`
(wrong value, including non-finite numbers, unknown or duplicate keys and
time going backwards).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Union

__all__ = [
    "MAX_SAFE_NUMBER",
    "AcquireResult",
    "BucketSpec",
    "TokenBucketLimiter",
    "parse_bucket_spec",
]

#: Largest magnitude accepted for integers used as capacity or time, so that
#: float results stay exact enough and never overflow.
MAX_SAFE_NUMBER = 2**53

_SPEC_FIELDS = ("key", "capacity", "refill_per_second")

Number = Union[int, float]


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum or value > MAX_SAFE_NUMBER:
        raise ValueError(
            f"{name} must be between {minimum} and {MAX_SAFE_NUMBER}, got {value}"
        )
    return value


def _check_real(name: str, value: Any) -> Fraction:
    """Validate a finite, safe-range real number and return it exactly."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
    elif abs(value) > MAX_SAFE_NUMBER:
        raise ValueError(f"{name} is out of range: {value}")
    return Fraction(value)


def _check_key(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError("key must be a non-empty string")
    return value


def _to_float(value: Fraction) -> float:
    """Convert to float; values beyond float range become ``math.inf``."""
    try:
        return float(value)
    except OverflowError:
        return math.inf


@dataclass(frozen=True)
class BucketSpec:
    """Configuration of one bucket, validated on construction."""

    key: str
    capacity: int
    refill_per_second: float

    def __post_init__(self) -> None:
        _check_key(self.key)
        _check_int("capacity", self.capacity, 1)
        rate = _check_real("refill_per_second", self.refill_per_second)
        if rate <= 0:
            raise ValueError(
                f"refill_per_second must be greater than 0, got {self.refill_per_second}"
            )


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one :meth:`TokenBucketLimiter.try_acquire` call.

    ``remaining`` is the token count after the call.  ``retry_after`` is the
    number of seconds until ``cost`` tokens are available: ``0.0`` when allowed.
    """

    key: str
    allowed: bool
    cost: int
    remaining: float
    retry_after: float


def parse_bucket_spec(record: Any) -> BucketSpec:
    """Build a :class:`BucketSpec` from a mapping with exactly the spec fields.

    Missing or unknown fields raise :class:`ValueError`; a record that is
    neither a mapping nor a :class:`BucketSpec` raises :class:`TypeError`.
    """
    if isinstance(record, BucketSpec):
        return record
    if not isinstance(record, Mapping):
        raise TypeError(f"bucket record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(k) for k in record if k not in _SPEC_FIELDS)
    if unknown:
        raise ValueError(f"unknown bucket fields: {', '.join(unknown)}")
    missing = [f for f in _SPEC_FIELDS if f not in record]
    if missing:
        raise ValueError(f"bucket record is missing fields: {', '.join(missing)}")
    return BucketSpec(
        key=record["key"],
        capacity=record["capacity"],
        refill_per_second=record["refill_per_second"],
    )


@dataclass
class _BucketState:
    spec: BucketSpec
    tokens: Fraction
    updated_at: Fraction | None


class TokenBucketLimiter:
    """Independent token buckets, one per key, sharing a deterministic clock.

    Keys are reported in sorted order by :meth:`keys`.
    """

    def __init__(self, specs: Iterable[BucketSpec | Mapping[str, Any]]) -> None:
        if isinstance(specs, (str, bytes, Mapping)) or not isinstance(specs, Iterable):
            raise TypeError("specs must be an iterable of bucket records")
        self._buckets: dict[str, _BucketState] = {}
        for record in specs:
            spec = parse_bucket_spec(record)
            if spec.key in self._buckets:
                raise ValueError(f"duplicate bucket key: {spec.key!r}")
            self._buckets[spec.key] = _BucketState(
                spec=spec, tokens=Fraction(spec.capacity), updated_at=None
            )

    def keys(self) -> list[str]:
        """Return the configured keys in sorted order."""
        return sorted(self._buckets)

    def spec(self, key: str) -> BucketSpec:
        """Return the configuration of ``key``."""
        return self._state(key).spec

    def available(self, key: str, now: Number) -> float:
        """Return the tokens available for ``key`` at time ``now`` (no consumption)."""
        now_f = _check_real("now", now)
        state = self._state(key)
        self._check_time(state, now_f)
        return _to_float(self._refilled(state, now_f))

    def wait_time(self, key: str, now: Number, cost: int = 1) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available; ``0.0`` if now."""
        now_f = _check_real("now", now)
        state = self._state(key)
        cost_i = self._check_cost(state, cost)
        self._check_time(state, now_f)
        return _to_float(self._wait(state, now_f, cost_i))

    def try_acquire(self, key: str, now: Number, cost: int = 1) -> AcquireResult:
        """Consume ``cost`` tokens at time ``now`` if the bucket holds enough.

        On refusal the bucket is left refilled to ``now`` but otherwise unchanged,
        and ``retry_after`` says how long to wait.
        """
        now_f = _check_real("now", now)
        state = self._state(key)
        cost_i = self._check_cost(state, cost)
        self._check_time(state, now_f)
        tokens = self._refilled(state, now_f)
        allowed = tokens >= cost_i
        if allowed:
            tokens -= cost_i
            retry = Fraction(0)
        else:
            retry = self._wait(state, now_f, cost_i)
        state.tokens = tokens
        state.updated_at = now_f
        return AcquireResult(
            key=key,
            allowed=allowed,
            cost=cost_i,
            remaining=_to_float(tokens),
            retry_after=_to_float(retry),
        )

    # -- internals -------------------------------------------------------

    def _state(self, key: Any) -> _BucketState:
        _check_key(key)
        try:
            return self._buckets[key]
        except KeyError:
            raise ValueError(f"unknown bucket key: {key!r}") from None

    @staticmethod
    def _check_cost(state: _BucketState, cost: Any) -> int:
        cost_i = _check_int("cost", cost, 1)
        if cost_i > state.spec.capacity:
            raise ValueError(
                f"cost {cost_i} exceeds capacity {state.spec.capacity} of {state.spec.key!r}"
            )
        return cost_i

    @staticmethod
    def _check_time(state: _BucketState, now: Fraction) -> None:
        if state.updated_at is not None and now < state.updated_at:
            raise ValueError(
                f"time moved backwards for {state.spec.key!r}: "
                f"{float(now)} < {float(state.updated_at)}"
            )

    @staticmethod
    def _refilled(state: _BucketState, now: Fraction) -> Fraction:
        if state.updated_at is None:
            return state.tokens
        gained = (now - state.updated_at) * Fraction(state.spec.refill_per_second)
        return min(Fraction(state.spec.capacity), state.tokens + gained)

    def _wait(self, state: _BucketState, now: Fraction, cost: int) -> Fraction:
        tokens = self._refilled(state, now)
        if tokens >= cost:
            return Fraction(0)
        return (cost - tokens) / Fraction(state.spec.refill_per_second)
