"""Deterministic multi-key token bucket rate limiter with burst ceilings.

Each key owns an independent bucket that starts full.  A bucket holds at most
``capacity`` tokens (the burst ceiling) and gains ``refill_rate`` tokens per
second of elapsed time, capped at the ceiling.  Time is supplied explicitly by
the caller, so identical call sequences always produce identical results.

``MultiKeyTokenBucket.acquire`` spends tokens when enough are available and
otherwise reports how long the caller should wait.  ``wait_time`` answers the
same question without mutating state.  Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = [
    "AcquireResult",
    "BucketPolicy",
    "MultiKeyTokenBucket",
    "refill_tokens",
]

# Tolerance for floating point drift when comparing token counts.
_EPSILON = 1e-9


def _finite_number(name: str, value: Any) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive_number(name: str, value: Any) -> float:
    number = _finite_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be greater than zero, got {value!r}")
    return number


def _non_negative_number(name: str, value: Any) -> float:
    number = _finite_number(name, value)
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return number


def _check_key(key: Any) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a string, got {type(key).__name__}")
    if not key:
        raise ValueError("key must not be empty")
    return key


@dataclass(frozen=True)
class BucketPolicy:
    """Burst ceiling and refill rate shared by every key of a limiter.

    ``capacity`` is the maximum number of tokens a bucket can hold, which is
    also the largest cost a single acquisition may request.  ``refill_rate``
    is the number of tokens added per second.
    """

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive_number("capacity", self.capacity))
        object.__setattr__(
            self, "refill_rate", _positive_number("refill_rate", self.refill_rate)
        )


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of an acquisition attempt.

    ``remaining`` is the token count after the attempt.  ``retry_after`` is the
    number of seconds to wait before the requested cost would be available; it
    is ``0.0`` when the attempt was allowed.
    """

    allowed: bool
    remaining: float
    retry_after: float


def refill_tokens(
    tokens: Any,
    capacity: Any,
    refill_rate: Any,
    elapsed_seconds: Any,
) -> float:
    """Return the token count after ``elapsed_seconds`` of refill, capped at ``capacity``."""
    current = _non_negative_number("tokens", tokens)
    ceiling = _positive_number("capacity", capacity)
    rate = _positive_number("refill_rate", refill_rate)
    elapsed = _non_negative_number("elapsed_seconds", elapsed_seconds)
    return min(ceiling, current + elapsed * rate)


class MultiKeyTokenBucket:
    """Independent token buckets keyed by string, all sharing one policy."""

    def __init__(self, policy: BucketPolicy) -> None:
        if not isinstance(policy, BucketPolicy):
            raise TypeError(f"policy must be a BucketPolicy, got {type(policy).__name__}")
        self._policy = policy
        # key -> (tokens, last_update_time)
        self._state: dict[str, tuple[float, float]] = {}

    @property
    def policy(self) -> BucketPolicy:
        return self._policy

    def keys(self) -> tuple[str, ...]:
        """Return every key seen so far, sorted for deterministic output."""
        return tuple(sorted(self._state))

    def available(self, key: str, now: float) -> float:
        """Return the tokens available for ``key`` at time ``now`` without mutating state."""
        _check_key(key)
        tokens, updated_at = self._project(key, now)
        return tokens

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Return seconds until ``cost`` tokens are available, ``0.0`` if available now."""
        _check_key(key)
        requested = self._validate_cost(cost)
        tokens, _ = self._project(key, now)
        return self._wait_for(tokens, requested)

    def acquire(self, key: str, now: float, cost: float = 1.0) -> AcquireResult:
        """Try to spend ``cost`` tokens from ``key``'s bucket at time ``now``."""
        _check_key(key)
        requested = self._validate_cost(cost)
        tokens, _ = self._project(key, now)
        if tokens + _EPSILON >= requested:
            remaining = max(0.0, tokens - requested)
            self._state[key] = (remaining, _finite_number("now", now))
            return AcquireResult(allowed=True, remaining=remaining, retry_after=0.0)
        self._state[key] = (tokens, _finite_number("now", now))
        return AcquireResult(
            allowed=False,
            remaining=tokens,
            retry_after=self._wait_for(tokens, requested),
        )

    def _validate_cost(self, cost: Any) -> float:
        requested = _positive_number("cost", cost)
        if requested > self._policy.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds bucket capacity {self._policy.capacity!r}"
            )
        return requested

    def _wait_for(self, tokens: float, requested: float) -> float:
        if tokens + _EPSILON >= requested:
            return 0.0
        return (requested - tokens) / self._policy.refill_rate

    def _project(self, key: str, now: Any) -> tuple[float, float]:
        """Return ``(tokens, now)`` for ``key`` refilled up to ``now``.

        Unknown keys start with a full bucket.  Time must be finite and must not
        move backwards for a key that was already seen.
        """
        current_time = _finite_number("now", now)
        if key not in self._state:
            return self._policy.capacity, current_time
        tokens, updated_at = self._state[key]
        if current_time < updated_at:
            raise ValueError(
                f"now {current_time!r} is earlier than last update {updated_at!r} for key {key!r}"
            )
        refilled = refill_tokens(
            tokens,
            self._policy.capacity,
            self._policy.refill_rate,
            current_time - updated_at,
        )
        return refilled, current_time
