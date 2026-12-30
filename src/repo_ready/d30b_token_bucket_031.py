"""Deterministic multi-key token bucket rate limiter (variant d30b-031).

Pure standard library.  Every key owns an independent bucket described by a
:class:`BucketPolicy`:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_tokens`` / ``refill_period_ms``: tokens added per period, so the
  refill rate is ``refill_tokens / refill_period_ms`` tokens per millisecond.

Time is injected as integer milliseconds (``now_ms``) and never read from a
clock, so results are reproducible.  Token counts are exact
:class:`fractions.Fraction` values, so refill math never rounds or overflows.

Buckets start full.  Each bucket remembers the time of its last update; time
must not go backwards for a key.  Wait-time estimates are rounded up to whole
milliseconds.

Invalid arguments raise :class:`TokenBucketError` (a ``ValueError``) when the
type is right but the value is not, and :class:`TypeError` when the type is
wrong.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "AcquireResult",
    "BucketPolicy",
    "BucketSnapshot",
    "TokenBucketError",
    "TokenBucketLimiter",
    "policy_from_mapping",
    "wait_time_ms",
]

_POLICY_FIELDS = ("capacity", "refill_tokens", "refill_period_ms")


class TokenBucketError(ValueError):
    """Raised when a token bucket argument or record has an invalid value."""


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise TokenBucketError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: Any) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key or key != key.strip():
        raise TokenBucketError(f"key must be non-empty without surrounding whitespace, got {key!r}")
    return key


@dataclass(frozen=True)
class BucketPolicy:
    """Burst ceiling and refill rate of one bucket."""

    capacity: int
    refill_tokens: int
    refill_period_ms: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_tokens", self.refill_tokens, 1)
        _check_int("refill_period_ms", self.refill_period_ms, 1)


def policy_from_mapping(record: Any) -> BucketPolicy:
    """Build a :class:`BucketPolicy` from a mapping with exactly the policy fields."""
    if not isinstance(record, Mapping):
        raise TypeError(f"policy record must be a mapping, got {type(record).__name__}")
    keys = set(record.keys())
    expected = set(_POLICY_FIELDS)
    if keys != expected:
        missing = sorted(expected - keys, key=str)
        extra = sorted(keys - expected, key=str)
        raise TokenBucketError(
            f"policy record must have exactly {list(_POLICY_FIELDS)}; "
            f"missing={missing}, unexpected={extra}"
        )
    return BucketPolicy(
        capacity=record["capacity"],
        refill_tokens=record["refill_tokens"],
        refill_period_ms=record["refill_period_ms"],
    )


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`TokenBucketLimiter.try_acquire`."""

    key: str
    allowed: bool
    cost: int
    tokens_left: Fraction
    retry_after_ms: int


@dataclass(frozen=True)
class BucketSnapshot:
    """Token level of one bucket at a given time, without changing state."""

    key: str
    tokens: Fraction
    capacity: int


def wait_time_ms(policy: BucketPolicy, tokens: Fraction, cost: int) -> int:
    """Whole milliseconds until ``cost`` tokens are available, 0 if already available."""
    if not isinstance(policy, BucketPolicy):
        raise TypeError(f"policy must be a BucketPolicy, got {type(policy).__name__}")
    if not isinstance(tokens, Fraction):
        raise TypeError(f"tokens must be a Fraction, got {type(tokens).__name__}")
    _check_int("cost", cost, 1)
    if cost > policy.capacity:
        raise TokenBucketError(f"cost {cost} exceeds bucket capacity {policy.capacity}")
    if tokens < 0 or tokens > policy.capacity:
        raise TokenBucketError(f"tokens must be within [0, {policy.capacity}], got {tokens}")
    deficit = cost - tokens
    if deficit <= 0:
        return 0
    return math.ceil(deficit * policy.refill_period_ms / policy.refill_tokens)


class TokenBucketLimiter:
    """Independent token buckets keyed by name, each with its own policy."""

    def __init__(self, policies: Mapping[str, BucketPolicy]) -> None:
        if not isinstance(policies, Mapping):
            raise TypeError(f"policies must be a mapping, got {type(policies).__name__}")
        if not policies:
            raise TokenBucketError("policies must contain at least one key")
        checked: dict[str, BucketPolicy] = {}
        for key, policy in policies.items():
            name = _check_key(key)
            if not isinstance(policy, BucketPolicy):
                raise TypeError(
                    f"policy for {name!r} must be a BucketPolicy, got {type(policy).__name__}"
                )
            checked[name] = policy
        self._policies: dict[str, BucketPolicy] = dict(sorted(checked.items()))
        # Each bucket starts full; ``updated_at`` is None until the first call.
        self._tokens: dict[str, Fraction] = {
            name: Fraction(policy.capacity) for name, policy in self._policies.items()
        }
        self._updated_at: dict[str, int | None] = {name: None for name in self._policies}

    @property
    def keys(self) -> tuple[str, ...]:
        """Configured keys in sorted order."""
        return tuple(self._policies)

    def _policy(self, key: Any) -> BucketPolicy:
        name = _check_key(key)
        if name not in self._policies:
            raise TokenBucketError(f"unknown key {name!r}")
        return self._policies[name]

    def _refilled(self, key: str, now_ms: int) -> Fraction:
        """Token level of ``key`` at ``now_ms``, computed without changing state."""
        policy = self._policies[key]
        tokens = self._tokens[key]
        last = self._updated_at[key]
        if last is None:
            return tokens
        if now_ms < last:
            raise TokenBucketError(
                f"now_ms {now_ms} is before the last update {last} for key {key!r}"
            )
        added = Fraction((now_ms - last) * policy.refill_tokens, policy.refill_period_ms)
        return min(Fraction(policy.capacity), tokens + added)

    def available(self, key: str, now_ms: int) -> Fraction:
        """Tokens available for ``key`` at ``now_ms``; does not change state."""
        policy = self._policy(key)
        _check_int("now_ms", now_ms, 0)
        return self._refilled(_check_key(key), now_ms)

    def wait_time_ms(self, key: str, now_ms: int, cost: int = 1) -> int:
        """Estimated milliseconds until ``cost`` tokens are available; does not change state."""
        policy = self._policy(key)
        _check_int("now_ms", now_ms, 0)
        _check_int("cost", cost, 1)
        return wait_time_ms(policy, self._refilled(_check_key(key), now_ms), cost)

    def try_acquire(self, key: str, now_ms: int, cost: int = 1) -> AcquireResult:
        """Spend ``cost`` tokens from ``key`` if available.

        A denied request spends nothing but still records the refill up to ``now_ms``.
        """
        policy = self._policy(key)
        name = _check_key(key)
        _check_int("now_ms", now_ms, 0)
        _check_int("cost", cost, 1)
        if cost > policy.capacity:
            raise TokenBucketError(f"cost {cost} exceeds bucket capacity {policy.capacity}")
        tokens = self._refilled(name, now_ms)
        wait = wait_time_ms(policy, tokens, cost)
        allowed = wait == 0
        if allowed:
            tokens -= cost
        self._tokens[name] = tokens
        self._updated_at[name] = now_ms
        return AcquireResult(
            key=name,
            allowed=allowed,
            cost=cost,
            tokens_left=tokens,
            retry_after_ms=wait,
        )

    def snapshot(self, now_ms: int) -> tuple[BucketSnapshot, ...]:
        """Token levels of every key at ``now_ms``, sorted by key; does not change state."""
        _check_int("now_ms", now_ms, 0)
        return tuple(
            BucketSnapshot(
                key=name,
                tokens=self._refilled(name, now_ms),
                capacity=policy.capacity,
            )
            for name, policy in self._policies.items()
        )
