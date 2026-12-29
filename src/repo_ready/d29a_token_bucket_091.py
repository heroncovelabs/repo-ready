"""Deterministic multi-key token bucket rate limiter (variant d29a-091).

Pure standard library.  Time is injected by the caller as seconds (``int``,
finite ``float`` or :class:`fractions.Fraction`); the limiter never reads a
wall clock, so identical inputs always produce identical decisions.

Each key owns a bucket that starts full, holds at most ``capacity`` tokens (the
burst ceiling) and refills continuously at ``refill_per_second``.  Refill math
uses exact :class:`~fractions.Fraction` arithmetic, so no rounding drift
accumulates across calls.

Public API:

- :class:`BucketConfig`: validated, frozen limiter configuration.
- :class:`Decision`: result of one :meth:`TokenBucketLimiter.acquire` call.
- :class:`KeyState`: point-in-time view of one key's bucket.
- :class:`TokenBucketLimiter`: stateful limiter over many keys.
- :func:`process_requests`: run a batch of mapping records in input order.

Errors: a value of the wrong type raises :class:`TypeError`; a value of the
right type that is out of range, non-finite, empty or moves time backwards
raises :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

__all__ = [
    "BucketConfig",
    "Decision",
    "KeyState",
    "Number",
    "TokenBucketLimiter",
    "process_requests",
]

Number = Union[int, float, Fraction]

_REQUEST_FIELDS = frozenset({"key", "now", "cost"})


def _check_number(name: str, value: object) -> Fraction:
    """Return ``value`` as an exact Fraction, rejecting bad types and non-finite floats."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return Fraction(value)
    # int and Fraction convert exactly; no float conversion, so no OverflowError.
    return Fraction(value)


def _check_time(name: str, value: object) -> Fraction:
    result = _check_number(name, value)
    if result < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return result


def _check_key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError("key must be a non-empty string")
    return value


def _check_cost(value: object, capacity: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"cost must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"cost must be >= 1, got {value}")
    if value > capacity:
        raise ValueError(f"cost {value} exceeds bucket capacity {capacity}")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Limiter parameters shared by every key.

    ``capacity`` is the burst ceiling: the most tokens a bucket can hold, and
    therefore the largest single request that can ever be granted.
    ``refill_per_second`` is the steady-state rate of new tokens.
    """

    capacity: int
    refill_per_second: Number

    def __post_init__(self) -> None:
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, int):
            raise TypeError(
                f"capacity must be an int, got {type(self.capacity).__name__}"
            )
        if self.capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {self.capacity}")
        rate = _check_number("refill_per_second", self.refill_per_second)
        if rate <= 0:
            raise ValueError(
                f"refill_per_second must be > 0, got {self.refill_per_second!r}"
            )


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire call.

    ``retry_after`` is ``0.0`` when allowed, otherwise the seconds until the
    requested cost would be available.  ``tokens_remaining`` is the balance
    after the call (unchanged for denied requests).
    """

    key: str
    allowed: bool
    cost: int
    tokens_remaining: float
    retry_after: float


@dataclass(frozen=True)
class KeyState:
    """Point-in-time view of one key's bucket at a given instant."""

    key: str
    tokens: float
    capacity: int


@dataclass
class _Bucket:
    tokens: Fraction
    updated_at: Fraction


class TokenBucketLimiter:
    """Stateful rate limiter over many keys, driven by an injected clock.

    All ``now`` values across all keys must be non-decreasing; a call with an
    earlier time raises :class:`ValueError`.  Keys are created lazily, full.
    """

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError(
                f"config must be a BucketConfig, got {type(config).__name__}"
            )
        self._config = config
        self._rate = _check_number("refill_per_second", config.refill_per_second)
        self._buckets: dict[str, _Bucket] = {}
        self._clock: Fraction | None = None

    @property
    def config(self) -> BucketConfig:
        return self._config

    def _advance_clock(self, now: Fraction) -> None:
        if self._clock is not None and now < self._clock:
            raise ValueError(
                f"now must not move backwards: {now} < last seen {self._clock}"
            )

    def _refilled(self, key: str, now: Fraction) -> _Bucket:
        """Return the bucket for ``key`` refilled to ``now`` without storing it."""
        capacity = Fraction(self._config.capacity)
        bucket = self._buckets.get(key)
        if bucket is None:
            return _Bucket(tokens=capacity, updated_at=now)
        elapsed = now - bucket.updated_at
        tokens = min(capacity, bucket.tokens + elapsed * self._rate)
        return _Bucket(tokens=tokens, updated_at=now)

    def _commit(self, key: str, bucket: _Bucket, now: Fraction) -> None:
        self._buckets[key] = bucket
        self._clock = now

    def acquire(self, key: object, now: Number, cost: object = 1) -> Decision:
        """Try to take ``cost`` tokens for ``key`` at time ``now``."""
        k = _check_key(key)
        t = _check_time("now", now)
        c = _check_cost(cost, self._config.capacity)
        self._advance_clock(t)
        bucket = self._refilled(k, t)
        if bucket.tokens >= c:
            bucket.tokens -= c
            self._commit(k, bucket, t)
            return Decision(k, True, c, float(bucket.tokens), 0.0)
        self._commit(k, bucket, t)
        wait = (Fraction(c) - bucket.tokens) / self._rate
        return Decision(k, False, c, float(bucket.tokens), float(wait))

    def wait_time(self, key: object, now: Number, cost: object = 1) -> float:
        """Seconds until ``cost`` tokens would be available; ``0.0`` if already available.

        Does not change any state.
        """
        k = _check_key(key)
        t = _check_time("now", now)
        c = _check_cost(cost, self._config.capacity)
        self._advance_clock(t)
        bucket = self._refilled(k, t)
        if bucket.tokens >= c:
            return 0.0
        return float((Fraction(c) - bucket.tokens) / self._rate)

    def tokens(self, key: object, now: Number) -> float:
        """Token balance of ``key`` at ``now``, without changing state."""
        k = _check_key(key)
        t = _check_time("now", now)
        self._advance_clock(t)
        return float(self._refilled(k, t).tokens)

    def keys(self) -> tuple[str, ...]:
        """Keys seen so far, sorted."""
        return tuple(sorted(self._buckets))

    def snapshot(self, now: Number) -> tuple[KeyState, ...]:
        """State of every known key at ``now``, sorted by key. Does not change state."""
        t = _check_time("now", now)
        self._advance_clock(t)
        return tuple(
            KeyState(k, float(self._refilled(k, t).tokens), self._config.capacity)
            for k in sorted(self._buckets)
        )


def process_requests(
    config: BucketConfig, records: Iterable[Mapping[str, object]]
) -> tuple[Decision, ...]:
    """Run request records through a fresh limiter, returning decisions in input order.

    Each record is a mapping with required ``key`` and ``now`` and optional
    ``cost`` (default ``1``).  Unknown fields are rejected.  Every record is
    validated before any request is executed, so a malformed record leaves no
    partial effect; the times across records must be non-decreasing.
    """
    if not isinstance(config, BucketConfig):
        raise TypeError(f"config must be a BucketConfig, got {type(config).__name__}")
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")

    validated: list[tuple[str, Fraction, int]] = []
    last: Fraction | None = None
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(
                f"record {index} must be a mapping, got {type(record).__name__}"
            )
        unknown = set(record) - _REQUEST_FIELDS
        if unknown:
            raise ValueError(f"record {index} has unknown fields: {sorted(unknown)}")
        if "key" not in record or "now" not in record:
            raise ValueError(f"record {index} must have 'key' and 'now'")
        try:
            k = _check_key(record["key"])
            t = _check_time("now", record["now"])
            c = _check_cost(record.get("cost", 1), config.capacity)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
        if last is not None and t < last:
            raise ValueError(f"record {index}: now must not move backwards")
        last = t
        validated.append((k, t, c))

    limiter = TokenBucketLimiter(config)
    return tuple(limiter.acquire(k, t, c) for k, t, c in validated)
