"""Deterministic multi-key token bucket rate limiter (variant d29a-111).

Pure standard library.  Time is an integer number of ticks supplied by the
caller (for example seconds or milliseconds since an arbitrary epoch), so no
wall clock is read and results never depend on the machine running them.

- :class:`BucketPolicy` describes one bucket: ``capacity`` is the burst
  ceiling (the most tokens a key can hold), and tokens refill at
  ``refill_amount`` tokens every ``refill_period`` ticks.
- :class:`TokenBucketLimiter` keeps one bucket per key.  Buckets start full.
  :meth:`TokenBucketLimiter.try_acquire` consumes tokens when enough are
  available; :meth:`TokenBucketLimiter.wait_time` estimates how many ticks
  pass before a cost becomes available.
- :func:`run_requests` replays request records (mappings with ``key``,
  ``now`` and optional ``cost``) in a deterministic order and returns one
  :class:`Decision` per record, in input order.

Token arithmetic uses :class:`fractions.Fraction`, so refills never drift
and ceilings and floors are exact.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "AcquireResult",
    "BucketPolicy",
    "BucketState",
    "Decision",
    "TokenBucketLimiter",
    "run_requests",
]

_REQUEST_FIELDS = frozenset({"key", "now", "cost"})


def _check_int(value: Any, name: str, *, minimum: int) -> int:
    """Return ``value`` if it is a real int (not bool) >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError("key must be a non-empty string")
    return value


@dataclass(frozen=True)
class BucketPolicy:
    """Limits shared by every key of a limiter.

    ``capacity`` is the burst ceiling: a full bucket holds that many tokens
    and never more.  Tokens refill at ``refill_amount`` per ``refill_period``
    ticks.
    """

    capacity: int
    refill_amount: int
    refill_period: int

    def __post_init__(self) -> None:
        _check_int(self.capacity, "capacity", minimum=1)
        _check_int(self.refill_amount, "refill_amount", minimum=1)
        _check_int(self.refill_period, "refill_period", minimum=1)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`TokenBucketLimiter.try_acquire`.

    ``remaining`` is the whole number of tokens left after the call.
    ``retry_after`` is 0 when allowed, otherwise the ticks until ``cost`` is
    available.
    """

    allowed: bool
    remaining: int
    retry_after: int


@dataclass(frozen=True)
class BucketState:
    """Snapshot of one key's bucket at a given time."""

    key: str
    available: int
    updated_at: int


@dataclass(frozen=True)
class Decision:
    """Result of one request replayed by :func:`run_requests`."""

    index: int
    key: str
    now: int
    cost: int
    allowed: bool
    remaining: int
    retry_after: int


@dataclass
class _Bucket:
    tokens: Fraction
    updated_at: int


class TokenBucketLimiter:
    """Rate limiter holding one token bucket per key under a shared policy."""

    def __init__(self, policy: BucketPolicy) -> None:
        if not isinstance(policy, BucketPolicy):
            raise TypeError(
                f"policy must be a BucketPolicy, got {type(policy).__name__}"
            )
        self._policy = policy
        self._buckets: dict[str, _Bucket] = {}

    @property
    def policy(self) -> BucketPolicy:
        return self._policy

    def _bucket(self, key: str, now: int) -> _Bucket:
        """Return the bucket for ``key`` refilled up to ``now``.

        Time must not move backwards for a key.  A new key starts full.
        """
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(tokens=Fraction(self._policy.capacity), updated_at=now)
            self._buckets[key] = bucket
            return bucket
        if now < bucket.updated_at:
            raise ValueError(
                f"now={now} is earlier than the last update {bucket.updated_at} "
                f"for key {key!r}"
            )
        elapsed = now - bucket.updated_at
        if elapsed:
            gained = Fraction(elapsed * self._policy.refill_amount, self._policy.refill_period)
            bucket.tokens = min(
                Fraction(self._policy.capacity), bucket.tokens + gained
            )
            bucket.updated_at = now
        return bucket

    def _check_cost(self, cost: Any) -> int:
        cost = _check_int(cost, "cost", minimum=1)
        if cost > self._policy.capacity:
            raise ValueError(
                f"cost {cost} exceeds the burst capacity {self._policy.capacity}; "
                "it can never be satisfied"
            )
        return cost

    def try_acquire(self, key: Any, now: Any, cost: Any = 1) -> AcquireResult:
        """Consume ``cost`` tokens for ``key`` at time ``now`` if available."""
        key = _check_key(key)
        now = _check_int(now, "now", minimum=0)
        cost = self._check_cost(cost)
        bucket = self._bucket(key, now)
        if bucket.tokens >= cost:
            bucket.tokens -= cost
            return AcquireResult(True, math.floor(bucket.tokens), 0)
        retry_after = self._ticks_until(bucket.tokens, cost)
        return AcquireResult(False, math.floor(bucket.tokens), retry_after)

    def _ticks_until(self, tokens: Fraction, cost: int) -> int:
        """Whole ticks (rounded up) until ``cost`` tokens are available."""
        missing = Fraction(cost) - tokens
        if missing <= 0:
            return 0
        ticks = missing * self._policy.refill_period / self._policy.refill_amount
        return math.ceil(ticks)

    def available(self, key: Any, now: Any) -> int:
        """Whole tokens available for ``key`` at ``now`` (does not consume)."""
        key = _check_key(key)
        now = _check_int(now, "now", minimum=0)
        bucket = self._bucket(key, now)
        return math.floor(bucket.tokens)

    def wait_time(self, key: Any, now: Any, cost: Any = 1) -> int:
        """Ticks from ``now`` until ``cost`` tokens are available for ``key``.

        Returns 0 when the request would be allowed now.  Does not consume.
        """
        key = _check_key(key)
        now = _check_int(now, "now", minimum=0)
        cost = self._check_cost(cost)
        bucket = self._bucket(key, now)
        return self._ticks_until(bucket.tokens, cost)

    def snapshot(self, now: Any) -> tuple[BucketState, ...]:
        """State of every known key at ``now``, sorted by key."""
        now = _check_int(now, "now", minimum=0)
        states = []
        for key in sorted(self._buckets):
            bucket = self._bucket(key, now)
            states.append(BucketState(key, math.floor(bucket.tokens), bucket.updated_at))
        return tuple(states)


def _parse_request(index: int, record: Any) -> tuple[str, int, int]:
    if not isinstance(record, Mapping):
        raise TypeError(
            f"request {index} must be a mapping, got {type(record).__name__}"
        )
    unknown = set(record) - _REQUEST_FIELDS
    if unknown:
        raise ValueError(f"request {index} has unknown fields: {sorted(map(str, unknown))}")
    for field in ("key", "now"):
        if field not in record:
            raise ValueError(f"request {index} is missing {field!r}")
    key = _check_key(record["key"])
    now = _check_int(record["now"], f"request {index} now", minimum=0)
    cost = _check_int(record.get("cost", 1), f"request {index} cost", minimum=1)
    return key, now, cost


def run_requests(
    policy: BucketPolicy, records: Iterable[Mapping[str, Any]]
) -> list[Decision]:
    """Replay request records against a fresh limiter and return decisions.

    Records are processed in ascending ``(now, input position)`` order so
    every key's time is non-decreasing; the result list follows input order.
    Each record is validated before any is replayed.
    """
    if not isinstance(policy, BucketPolicy):
        raise TypeError(f"policy must be a BucketPolicy, got {type(policy).__name__}")
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    parsed = [_parse_request(i, r) for i, r in enumerate(records)]
    limiter = TokenBucketLimiter(policy)
    for key, _now, cost in parsed:
        limiter._check_cost(cost)
    order = sorted(range(len(parsed)), key=lambda i: (parsed[i][1], i))
    results: list[Decision | None] = [None] * len(parsed)
    for i in order:
        key, now, cost = parsed[i]
        outcome = limiter.try_acquire(key, now, cost)
        results[i] = Decision(
            index=i,
            key=key,
            now=now,
            cost=cost,
            allowed=outcome.allowed,
            remaining=outcome.remaining,
            retry_after=outcome.retry_after,
        )
    return [d for d in results if d is not None]
