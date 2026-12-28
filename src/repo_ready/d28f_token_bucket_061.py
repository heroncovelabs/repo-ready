"""Deterministic multi-key token bucket rate limiter (variant d28f-061).

Each key owns a bucket that holds at most ``capacity`` tokens; that capacity is
the burst ceiling.  Buckets start full.  Tokens refill continuously at
``refill_per_second`` and are capped at the burst ceiling.  A request for
``cost`` tokens is allowed only when the refilled bucket holds at least that
many tokens; a denied request consumes nothing and reports how long to wait.

Time is supplied by the caller as a number of seconds, so the limiter never
reads a clock and identical inputs always produce identical results.  The
clock of each key must not run backwards.

Errors: a value of the wrong type raises :class:`TypeError`; a value of the
right type that is out of range (including non-finite floats, integers too
large to convert to ``float``, empty keys, and costs above the burst ceiling)
raises :class:`ValueError`.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math

__all__ = [
    "AcquireResult",
    "BucketState",
    "MultiKeyTokenBucket",
    "RateLimit",
    "process_records",
]

_Number = int | float


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be str, not {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be int or float, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_time(value: object, name: str = "now") -> float:
    number = _check_number(value, name)
    if number < 0:
        raise ValueError(f"{name} must be >= 0")
    return number


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class RateLimit:
    """Burst ceiling and refill rate for one bucket.

    ``capacity`` is the most tokens a bucket can hold (the burst ceiling) and
    must be an integer >= 1.  ``refill_per_second`` is the steady refill rate
    in tokens per second and must be finite and > 0.
    """

    capacity: int
    refill_per_second: float

    def __post_init__(self) -> None:
        _check_int(self.capacity, "capacity", 1)
        rate = _check_number(self.refill_per_second, "refill_per_second")
        if rate <= 0:
            raise ValueError("refill_per_second must be > 0")


@dataclass(frozen=True)
class BucketState:
    """Stored tokens for one key and the time they were last brought up to date."""

    tokens: float
    updated_at: float


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``tokens_remaining`` is the refilled balance after the attempt.
    ``retry_after`` is 0.0 when allowed, otherwise the seconds until ``cost``
    tokens will be available.
    """

    key: str
    allowed: bool
    cost: int
    tokens_remaining: float
    retry_after: float


def _refill(state: BucketState, now: float, limit: RateLimit) -> float:
    elapsed = now - state.updated_at
    tokens = state.tokens + elapsed * limit.refill_per_second
    return min(float(limit.capacity), tokens)


class MultiKeyTokenBucket:
    """Token buckets for many keys sharing a default rate limit.

    ``default_limit`` applies to any key without an override set through
    :meth:`set_limit`.  Keys are kept in sorted order by :meth:`keys`.
    """

    def __init__(self, default_limit: RateLimit) -> None:
        if not isinstance(default_limit, RateLimit):
            raise TypeError(
                f"default_limit must be RateLimit, not {type(default_limit).__name__}"
            )
        self._default = default_limit
        self._limits: dict[str, RateLimit] = {}
        self._states: dict[str, BucketState] = {}

    def limit_for(self, key: str) -> RateLimit:
        """Return the rate limit that applies to ``key``."""
        key = _check_key(key)
        return self._limits.get(key, self._default)

    def set_limit(self, key: str, limit: RateLimit) -> None:
        """Override the rate limit for ``key``.

        A bucket already holding more tokens than the new burst ceiling is
        clamped down to it.
        """
        key = _check_key(key)
        if not isinstance(limit, RateLimit):
            raise TypeError(f"limit must be RateLimit, not {type(limit).__name__}")
        self._limits[key] = limit
        state = self._states.get(key)
        if state is not None and state.tokens > limit.capacity:
            self._states[key] = BucketState(float(limit.capacity), state.updated_at)

    def keys(self) -> list[str]:
        """Return every key that has been seen, sorted."""
        return sorted(self._states)

    def state(self, key: str) -> BucketState | None:
        """Return the stored state for ``key``, or None if it was never seen."""
        return self._states.get(_check_key(key))

    def available(self, key: str, now: _Number) -> float:
        """Return the refilled token balance of ``key`` at time ``now``.

        Does not change the stored state.  An unseen key reports a full bucket.
        """
        key = _check_key(key)
        t = _check_time(now)
        limit = self.limit_for(key)
        state = self._states.get(key)
        if state is None:
            return float(limit.capacity)
        self._check_monotonic(key, state, t)
        return _refill(state, t, limit)

    def wait_time(self, key: str, now: _Number, cost: int = 1) -> float:
        """Return seconds from ``now`` until ``cost`` tokens are available.

        Returns 0.0 when the request would be allowed now.  Does not change
        the stored state.
        """
        key = _check_key(key)
        t = _check_time(now)
        cost = self._check_cost(key, cost)
        balance = self.available(key, t)
        if balance >= cost:
            return 0.0
        return (cost - balance) / self.limit_for(key).refill_per_second

    def try_acquire(self, key: str, now: _Number, cost: int = 1) -> AcquireResult:
        """Take ``cost`` tokens from ``key`` at time ``now`` if available.

        Refills the bucket up to ``now`` and stores the new state.  A denied
        request leaves the tokens untouched.
        """
        key = _check_key(key)
        t = _check_time(now)
        cost = self._check_cost(key, cost)
        limit = self.limit_for(key)
        state = self._states.get(key)
        if state is None:
            balance = float(limit.capacity)
        else:
            self._check_monotonic(key, state, t)
            balance = _refill(state, t, limit)

        if balance >= cost:
            remaining = balance - cost
            self._states[key] = BucketState(remaining, t)
            return AcquireResult(key, True, cost, remaining, 0.0)

        self._states[key] = BucketState(balance, t)
        retry = (cost - balance) / limit.refill_per_second
        return AcquireResult(key, False, cost, balance, retry)

    def _check_cost(self, key: str, cost: object) -> int:
        value = _check_int(cost, "cost", 1)
        ceiling = self.limit_for(key).capacity
        if value > ceiling:
            raise ValueError(
                f"cost {value} exceeds burst ceiling {ceiling} for key {key!r}"
            )
        return value

    @staticmethod
    def _check_monotonic(key: str, state: BucketState, now: float) -> None:
        if now < state.updated_at:
            raise ValueError(
                f"time went backwards for key {key!r}: {now} < {state.updated_at}"
            )


def process_records(
    bucket: MultiKeyTokenBucket,
    records: Sequence[tuple[str, _Number, int]] | Iterable[tuple[str, _Number, int]],
) -> list[AcquireResult]:
    """Apply ``(key, now, cost)`` records to ``bucket`` in deterministic order.

    Every record is validated (shape, values, burst ceiling, clock order)
    before any is applied, so a bad record leaves the bucket unchanged.  Records are applied sorted by time, with
    ties kept in input order.  The returned list follows the input order.
    """
    if not isinstance(bucket, MultiKeyTokenBucket):
        raise TypeError(
            f"bucket must be MultiKeyTokenBucket, not {type(bucket).__name__}"
        )
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of (key, now, cost) tuples")

    checked: list[tuple[str, float, int]] = []
    for index, record in enumerate(records):
        if not isinstance(record, tuple) or len(record) != 3:
            raise TypeError(f"record {index} must be a (key, now, cost) tuple")
        key, now, cost = record
        key = _check_key(key)
        t = _check_time(now)
        cost_value = _check_int(cost, "cost", 1)
        checked.append((key, t, cost_value))

    for key, t, cost_value in checked:
        bucket._check_cost(key, cost_value)
        state = bucket.state(key)
        if state is not None:
            bucket._check_monotonic(key, state, t)

    order = sorted(range(len(checked)), key=lambda i: (checked[i][1], i))
    results: list[AcquireResult | None] = [None] * len(checked)
    for i in order:
        key, t, cost_value = checked[i]
        results[i] = bucket.try_acquire(key, t, cost_value)
    return [r for r in results if r is not None]
