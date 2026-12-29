"""Deterministic multi-key token bucket rate limiter (variant d29a-101).

Each key owns an independent bucket that starts full, holds at most
``burst`` tokens (the burst ceiling), and refills continuously at
``rate`` tokens per second.  All time is supplied by the caller as a
number of seconds, so identical inputs always produce identical results.

Public API:

* :class:`RatePolicy` - immutable ``rate`` / ``burst`` pair.
* :class:`AcquireResult` - outcome of one acquire attempt.
* :class:`TokenBucketLimiter` - multi-key limiter with per-key overrides.
* :class:`Request` and :func:`simulate` - ordered replay of request records.

Errors: a value of the wrong type raises :class:`TypeError`; a value of the
right type that is out of range, non-finite, or not representable raises
:class:`ValueError`.  Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

__all__ = [
    "AcquireResult",
    "RatePolicy",
    "Request",
    "TokenBucketLimiter",
    "simulate",
]


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float, or raise a precise error."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


def _check_key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, not {type(value).__name__}")
    if not value:
        raise ValueError("key must be a non-empty string")
    return value


def _check_now(value: object) -> float:
    now = _check_real("now", value)
    if now < 0:
        raise ValueError("now must be non-negative")
    return now


@dataclass(frozen=True)
class RatePolicy:
    """Refill ``rate`` tokens per second up to a ``burst`` ceiling.

    ``rate`` must be a finite number greater than zero.  ``burst`` must be an
    int of at least 1; it is both the bucket capacity and the largest cost a
    single acquire may request.
    """

    rate: float
    burst: int

    def __post_init__(self) -> None:
        rate = _check_real("rate", self.rate)
        if rate <= 0:
            raise ValueError("rate must be greater than zero")
        burst = _check_int("burst", self.burst)
        if burst < 1:
            raise ValueError("burst must be at least 1")
        object.__setattr__(self, "rate", rate)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of an acquire attempt.

    ``remaining`` is the token count after the attempt.  ``retry_after`` is
    the number of seconds until the requested cost would be available (0.0
    when ``allowed`` is true).
    """

    key: str
    allowed: bool
    cost: int
    remaining: float
    retry_after: float


@dataclass(frozen=True)
class _Bucket:
    tokens: float
    updated_at: float


@dataclass(frozen=True)
class Request:
    """One request record for :func:`simulate`.

    ``at`` is the time in seconds, ``cost`` the number of tokens requested.
    """

    key: str
    at: float
    cost: int = 1

    def __post_init__(self) -> None:
        _check_key(self.key)
        _check_now(self.at)
        cost = _check_int("cost", self.cost)
        if cost < 1:
            raise ValueError("cost must be at least 1")


def _check_cost(value: object, policy: RatePolicy) -> int:
    cost = _check_int("cost", value)
    if cost < 1:
        raise ValueError("cost must be at least 1")
    if cost > policy.burst:
        raise ValueError(f"cost {cost} exceeds burst ceiling {policy.burst}")
    return cost


class TokenBucketLimiter:
    """Multi-key token bucket limiter.

    ``default_policy`` applies to every key without an entry in
    ``overrides``.  Keys are created lazily, starting with a full bucket at the
    first time they are touched.  Times must not go backwards for a given key.
    """

    def __init__(
        self,
        default_policy: RatePolicy,
        overrides: Mapping[str, RatePolicy] | None = None,
    ) -> None:
        if not isinstance(default_policy, RatePolicy):
            raise TypeError("default_policy must be a RatePolicy")
        self._default = default_policy
        self._overrides: dict[str, RatePolicy] = {}
        if overrides is not None:
            if not isinstance(overrides, Mapping):
                raise TypeError("overrides must be a mapping")
            for key, policy in overrides.items():
                _check_key(key)
                if not isinstance(policy, RatePolicy):
                    raise TypeError(f"override for {key!r} must be a RatePolicy")
                self._overrides[key] = policy
        self._buckets: dict[str, _Bucket] = {}

    def policy_for(self, key: str) -> RatePolicy:
        """Return the policy that governs ``key``."""
        _check_key(key)
        return self._overrides.get(key, self._default)

    def keys(self) -> list[str]:
        """Return the keys with tracked state, in sorted order."""
        return sorted(self._buckets)

    def _state_at(self, key: str, policy: RatePolicy, now: float) -> tuple[float, float]:
        """Return ``(tokens, now)`` for ``key`` after refilling to ``now``.

        Does not mutate the limiter.
        """
        bucket = self._buckets.get(key)
        if bucket is None:
            return float(policy.burst), now
        if now < bucket.updated_at:
            raise ValueError(
                f"now ({now}) is earlier than last update ({bucket.updated_at}) for key {key!r}"
            )
        elapsed = now - bucket.updated_at
        tokens = min(float(policy.burst), bucket.tokens + elapsed * policy.rate)
        return tokens, now

    def peek(self, key: str, now: float) -> float:
        """Return the tokens available for ``key`` at ``now`` without consuming."""
        _check_key(key)
        now = _check_now(now)
        tokens, _ = self._state_at(key, self.policy_for(key), now)
        return tokens

    def wait_time(self, key: str, cost: int, now: float) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available (0.0 if now)."""
        _check_key(key)
        now = _check_now(now)
        policy = self.policy_for(key)
        cost = _check_cost(cost, policy)
        tokens, _ = self._state_at(key, policy, now)
        if tokens >= cost:
            return 0.0
        return (cost - tokens) / policy.rate

    def try_acquire(self, key: str, now: float, cost: int = 1) -> AcquireResult:
        """Consume ``cost`` tokens for ``key`` at ``now`` if available."""
        _check_key(key)
        now = _check_now(now)
        policy = self.policy_for(key)
        cost = _check_cost(cost, policy)
        tokens, now = self._state_at(key, policy, now)
        if tokens >= cost:
            tokens -= cost
            allowed = True
            retry_after = 0.0
        else:
            allowed = False
            retry_after = (cost - tokens) / policy.rate
        self._buckets[key] = _Bucket(tokens=tokens, updated_at=now)
        return AcquireResult(
            key=key,
            allowed=allowed,
            cost=cost,
            remaining=tokens,
            retry_after=retry_after,
        )


def simulate(
    limiter: TokenBucketLimiter, requests: Sequence[Request]
) -> list[AcquireResult]:
    """Apply ``requests`` to ``limiter`` in deterministic order.

    Requests are processed by ascending ``at``; ties keep their input order.
    The result list follows the same processing order.
    """
    if not isinstance(limiter, TokenBucketLimiter):
        raise TypeError("limiter must be a TokenBucketLimiter")
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence):
        raise TypeError("requests must be a sequence of Request records")
    for index, item in enumerate(requests):
        if not isinstance(item, Request):
            raise TypeError(f"requests[{index}] must be a Request, not {type(item).__name__}")
    ordered = sorted(enumerate(requests), key=lambda pair: (pair[1].at, pair[0]))
    return [
        limiter.try_acquire(req.key, req.at, req.cost) for _, req in ordered
    ]
