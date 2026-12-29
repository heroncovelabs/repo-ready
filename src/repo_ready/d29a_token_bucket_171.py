"""Deterministic multi-key token bucket rate limiter (variant d29a-171).

Pure standard library.  Time is never read from the wall clock: every call
takes ``now_ms``, a non-negative integer number of milliseconds chosen by the
caller, so results depend only on the inputs.

Each key owns an independent bucket that starts full at ``capacity`` tokens.
Tokens refill at ``refill_tokens`` per ``refill_interval_ms`` milliseconds,
capped at ``capacity``.  Refill is computed with exact :class:`fractions.Fraction`
arithmetic, so no fractional progress is lost between calls.

A single request may take at most ``burst`` tokens (the burst ceiling, which
is never more than ``capacity``).  A request that cannot be satisfied is
denied without consuming anything and reports how long the caller should wait.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil

__all__ = [
    "AcquireResult",
    "BucketSnapshot",
    "MultiKeyTokenBucket",
    "TokenBucketPolicy",
    "policy_from_mapping",
]

_POLICY_FIELDS = frozenset({"capacity", "refill_tokens", "refill_interval_ms", "burst"})


def _check_int(value: object, name: str, minimum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> str:
    if type(key) is not str:
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key.strip():
        raise ValueError("key must not be empty or whitespace-only")
    return key


@dataclass(frozen=True)
class TokenBucketPolicy:
    """Limits shared by every key of a :class:`MultiKeyTokenBucket`.

    - ``capacity``: maximum tokens a bucket can hold (>= 1).
    - ``refill_tokens``: tokens added per refill interval (>= 1).
    - ``refill_interval_ms``: length of the refill interval in ms (>= 1).
    - ``burst``: largest cost one request may take; defaults to ``capacity``
      and must satisfy ``1 <= burst <= capacity``.
    """

    capacity: int
    refill_tokens: int
    refill_interval_ms: int
    burst: int | None = None

    def __post_init__(self) -> None:
        _check_int(self.capacity, "capacity", 1)
        _check_int(self.refill_tokens, "refill_tokens", 1)
        _check_int(self.refill_interval_ms, "refill_interval_ms", 1)
        if self.burst is None:
            object.__setattr__(self, "burst", self.capacity)
        else:
            _check_int(self.burst, "burst", 1)
            if self.burst > self.capacity:
                raise ValueError(f"burst ({self.burst}) must not exceed capacity ({self.capacity})")

    @property
    def refill_rate(self) -> Fraction:
        """Tokens per millisecond, exact."""
        return Fraction(self.refill_tokens, self.refill_interval_ms)


def policy_from_mapping(record: object) -> TokenBucketPolicy:
    """Build a policy from a mapping with the policy field names.

    Unknown or missing keys are rejected rather than ignored.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"policy record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(k) for k in record if k not in _POLICY_FIELDS)
    if unknown:
        raise ValueError(f"unknown policy field(s): {', '.join(unknown)}")
    missing = sorted(_POLICY_FIELDS - set(record) - {"burst"})
    if missing:
        raise ValueError(f"missing policy field(s): {', '.join(missing)}")
    return TokenBucketPolicy(
        capacity=record["capacity"],
        refill_tokens=record["refill_tokens"],
        refill_interval_ms=record["refill_interval_ms"],
        burst=record.get("burst"),
    )


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`MultiKeyTokenBucket.acquire`.

    ``remaining`` is the whole number of tokens left after the call.
    ``retry_after_ms`` is 0 when allowed, otherwise the ms until the request
    would be satisfied at the current refill rate.
    """

    key: str
    allowed: bool
    cost: int
    remaining: int
    retry_after_ms: int


@dataclass(frozen=True)
class BucketSnapshot:
    """Read-only view of one key's bucket at a given time."""

    key: str
    available: int
    capacity: int
    updated_at_ms: int


@dataclass
class _Bucket:
    tokens: Fraction
    updated_at_ms: int


@dataclass
class MultiKeyTokenBucket:
    """Independent token buckets keyed by ``str``, sharing one policy.

    Time must not run backwards for a given key: a call whose ``now_ms`` is
    earlier than that key's last update raises ``ValueError``.
    """

    policy: TokenBucketPolicy
    _buckets: dict[str, _Bucket] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.policy, TokenBucketPolicy):
            raise TypeError(f"policy must be a TokenBucketPolicy, got {type(self.policy).__name__}")

    def _refilled(self, key: str, now_ms: int) -> _Bucket:
        """Return the bucket for ``key`` refilled up to ``now_ms``."""
        _check_key(key)
        _check_int(now_ms, "now_ms", 0)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(tokens=Fraction(self.policy.capacity), updated_at_ms=now_ms)
            self._buckets[key] = bucket
            return bucket
        if now_ms < bucket.updated_at_ms:
            raise ValueError(
                f"now_ms ({now_ms}) is earlier than last update ({bucket.updated_at_ms}) for key {key!r}"
            )
        elapsed = now_ms - bucket.updated_at_ms
        if elapsed:
            bucket.tokens = min(
                Fraction(self.policy.capacity),
                bucket.tokens + elapsed * self.policy.refill_rate,
            )
            bucket.updated_at_ms = now_ms
        return bucket

    def _check_cost(self, cost: object) -> int:
        _check_int(cost, "cost", 1)
        if cost > self.policy.burst:
            raise ValueError(f"cost ({cost}) exceeds burst ceiling ({self.policy.burst})")
        return cost

    def _wait_ms(self, tokens: Fraction, cost: int) -> int:
        if tokens >= cost:
            return 0
        missing = Fraction(cost) - tokens
        return ceil(missing / self.policy.refill_rate)

    def acquire(self, key: str, now_ms: int, cost: int = 1) -> AcquireResult:
        """Take ``cost`` tokens for ``key`` if available, else deny without taking any."""
        cost = self._check_cost(cost)
        bucket = self._refilled(key, now_ms)
        if bucket.tokens >= cost:
            bucket.tokens -= cost
            return AcquireResult(key, True, cost, int(bucket.tokens), 0)
        return AcquireResult(key, False, cost, int(bucket.tokens), self._wait_ms(bucket.tokens, cost))

    def wait_time_ms(self, key: str, now_ms: int, cost: int = 1) -> int:
        """Milliseconds until ``cost`` tokens would be available; 0 if available now.

        Does not consume tokens.
        """
        cost = self._check_cost(cost)
        bucket = self._refilled(key, now_ms)
        return self._wait_ms(bucket.tokens, cost)

    def available(self, key: str, now_ms: int) -> int:
        """Whole tokens available for ``key`` at ``now_ms``; does not consume any."""
        return int(self._refilled(key, now_ms).tokens)

    def snapshot(self, now_ms: int) -> tuple[BucketSnapshot, ...]:
        """Refilled view of every known key, sorted by key."""
        _check_int(now_ms, "now_ms", 0)
        out = []
        for key in sorted(self._buckets):
            bucket = self._refilled(key, now_ms)
            out.append(BucketSnapshot(key, int(bucket.tokens), self.policy.capacity, bucket.updated_at_ms))
        return tuple(out)

    def keys(self) -> tuple[str, ...]:
        """Known keys in sorted order."""
        return tuple(sorted(self._buckets))
