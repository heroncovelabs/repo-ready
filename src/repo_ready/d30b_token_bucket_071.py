"""Deterministic multi-key token bucket rate limiter (variant d30b-071).

Pure standard library.  Each key owns a bucket that holds at most ``burst``
tokens (the burst ceiling) and refills continuously at ``rate_per_second``.
A request for ``cost`` tokens is allowed when the bucket holds at least that
many tokens; otherwise it is refused and the limiter reports how long the
caller should wait.

There is no clock access: every operation takes the current time ``now`` in
seconds from the caller, so results depend only on the inputs.  Times for a
given key must not go backwards.

Refill math, for a bucket last updated at ``t0`` with ``tokens`` left::

    tokens(t) = min(burst, tokens + (t - t0) * rate_per_second)

A new key starts full (``tokens == burst``) at its first observed time.
Wait estimates are ``max(0, cost - tokens(now)) / rate_per_second``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "VARIANT",
    "BucketPolicy",
    "Decision",
    "TokenBucketLimiter",
    "TokenBucketState",
]

VARIANT = "d30b-071"


def _check_number(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be represented") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}")
    return number


def _check_int(name: str, value: object, minimum: int) -> int:
    """Return ``value`` as an int that is at least ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> str:
    """Return ``key`` if it is a non-blank string."""
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key.strip():
        raise ValueError("key must be a non-blank string")
    return key


@dataclass(frozen=True)
class BucketPolicy:
    """Refill rate and burst ceiling for one bucket.

    ``rate_per_second`` is the refill speed in tokens per second (finite and
    positive); ``burst`` is the maximum number of tokens a bucket can hold
    (an int of at least 1).
    """

    rate_per_second: float
    burst: int

    def __post_init__(self) -> None:
        rate = _check_number("rate_per_second", self.rate_per_second)
        if rate <= 0:
            raise ValueError(f"rate_per_second must be > 0, got {rate!r}")
        object.__setattr__(self, "rate_per_second", rate)
        object.__setattr__(self, "burst", _check_int("burst", self.burst, 1))


@dataclass(frozen=True)
class TokenBucketState:
    """Stored state of one bucket, as of ``updated_at``."""

    key: str
    tokens: float
    updated_at: float


@dataclass(frozen=True)
class Decision:
    """Outcome of :meth:`TokenBucketLimiter.acquire`.

    ``retry_after`` is 0.0 when allowed, otherwise the seconds until the
    request would succeed.  ``tokens_after`` is the balance after the call.
    """

    key: str
    allowed: bool
    tokens_after: float
    retry_after: float


class TokenBucketLimiter:
    """Token buckets keyed by string, with a default policy and overrides."""

    def __init__(
        self,
        default_policy: BucketPolicy,
        overrides: Mapping[str, BucketPolicy] | None = None,
    ) -> None:
        if not isinstance(default_policy, BucketPolicy):
            raise TypeError(
                "default_policy must be a BucketPolicy, "
                f"got {type(default_policy).__name__}"
            )
        policies: dict[str, BucketPolicy] = {}
        if overrides is not None:
            if not isinstance(overrides, Mapping):
                raise TypeError(
                    f"overrides must be a mapping, got {type(overrides).__name__}"
                )
            for key, policy in overrides.items():
                checked_key = _check_key(key)
                if not isinstance(policy, BucketPolicy):
                    raise TypeError(
                        f"override for {checked_key!r} must be a BucketPolicy, "
                        f"got {type(policy).__name__}"
                    )
                policies[checked_key] = policy
        self._default = default_policy
        self._policies = policies
        self._buckets: dict[str, tuple[float, float]] = {}

    def policy_for(self, key: str) -> BucketPolicy:
        """Return the policy that applies to ``key``."""
        checked = _check_key(key)
        return self._policies.get(checked, self._default)

    def keys(self) -> tuple[str, ...]:
        """Return the keys with stored state, sorted."""
        return tuple(sorted(self._buckets))

    def states(self) -> tuple[TokenBucketState, ...]:
        """Return the stored state of every known key, sorted by key."""
        return tuple(
            TokenBucketState(key=key, tokens=tokens, updated_at=updated)
            for key, (tokens, updated) in sorted(self._buckets.items())
        )

    def peek(self, key: str, now: float) -> float:
        """Return the tokens available for ``key`` at ``now``, without mutating."""
        policy = self.policy_for(key)
        return self._refilled(key, policy, now)

    def wait_time(self, key: str, now: float, cost: int = 1) -> float:
        """Return seconds from ``now`` until ``cost`` tokens are available."""
        policy = self.policy_for(key)
        checked_cost = self._check_cost(policy, cost)
        tokens = self._refilled(key, policy, now)
        return max(0.0, checked_cost - tokens) / policy.rate_per_second

    def acquire(self, key: str, now: float, cost: int = 1) -> Decision:
        """Try to take ``cost`` tokens for ``key`` at ``now``.

        The bucket is refilled to ``now`` in either case; tokens are only
        deducted when the request is allowed.
        """
        policy = self.policy_for(key)
        checked_cost = self._check_cost(policy, cost)
        checked_key = _check_key(key)
        current_time = _check_number("now", now)
        tokens = self._refilled(checked_key, policy, current_time)
        if tokens >= checked_cost:
            tokens -= checked_cost
            retry_after = 0.0
            allowed = True
        else:
            retry_after = (checked_cost - tokens) / policy.rate_per_second
            allowed = False
        self._buckets[checked_key] = (tokens, current_time)
        return Decision(
            key=checked_key,
            allowed=allowed,
            tokens_after=tokens,
            retry_after=retry_after,
        )

    @staticmethod
    def _check_cost(policy: BucketPolicy, cost: object) -> int:
        checked = _check_int("cost", cost, 1)
        if checked > policy.burst:
            raise ValueError(
                f"cost {checked} exceeds burst {policy.burst}; it can never be allowed"
            )
        return checked

    def _refilled(self, key: str, policy: BucketPolicy, now: object) -> float:
        """Validate the key and time, then return the refilled balance."""
        checked_key = _check_key(key)
        current_time = _check_number("now", now)
        tokens, last = self._buckets.get(checked_key, (float(policy.burst), current_time))
        if current_time < last:
            raise ValueError(
                f"now ({current_time!r}) is before the last update "
                f"({last!r}) for key {checked_key!r}"
            )
        elapsed = current_time - last
        return min(float(policy.burst), tokens + elapsed * policy.rate_per_second)
