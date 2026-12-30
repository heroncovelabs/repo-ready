"""Deterministic multi-key token bucket rate limiter (variant d30b-021).

Time is an integer tick supplied by the caller, so no wall clock is read and
identical inputs always produce identical decisions.  Each key owns an
independent bucket that starts full (``capacity`` tokens) when first seen.
Refill is exact: a :class:`~fractions.Fraction` accrues
``refill_amount / refill_period`` tokens per tick, capped at the burst
ceiling ``capacity``.

Errors:

* ``TypeError`` for a value of the wrong type (``bool`` is never accepted
  where an ``int`` is required).
* ``ValueError`` for a right-typed value that is out of range, empty, or
  otherwise invalid (including a clock that moves backwards for a key).

Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

__all__ = [
    "AcquireResult",
    "BucketSpec",
    "BucketState",
    "Decision",
    "MultiKeyTokenBucket",
    "Request",
    "replay",
]


def _check_int(name: str, value: object, minimum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> str:
    if type(key) is not str:
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key.strip():
        raise ValueError("key must be a non-empty string")
    return key


@dataclass(frozen=True)
class BucketSpec:
    """Limits shared by every key of a limiter.

    ``capacity`` is the burst ceiling, ``refill_amount`` tokens are added every
    ``refill_period`` ticks.
    """

    capacity: int
    refill_amount: int
    refill_period: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_amount", self.refill_amount, 1)
        _check_int("refill_period", self.refill_period, 1)

    @property
    def rate(self) -> Fraction:
        """Tokens added per tick."""
        return Fraction(self.refill_amount, self.refill_period)


@dataclass(frozen=True)
class BucketState:
    """Token level of one bucket as of tick ``updated_at``."""

    tokens: Fraction
    updated_at: int


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`MultiKeyTokenBucket.try_acquire`.

    ``remaining`` is the token level after the attempt; ``retry_after`` is the
    number of ticks until ``cost`` tokens would be available (0 when allowed).
    """

    allowed: bool
    remaining: Fraction
    retry_after: int


@dataclass(frozen=True)
class Request:
    """One rate-limit request for :func:`replay`."""

    key: str
    cost: int
    now: int

    def __post_init__(self) -> None:
        _check_key(self.key)
        _check_int("cost", self.cost, 1)
        _check_int("now", self.now, 0)


@dataclass(frozen=True)
class Decision:
    """A replayed request together with its outcome."""

    key: str
    cost: int
    now: int
    allowed: bool
    remaining: Fraction
    retry_after: int


class MultiKeyTokenBucket:
    """Independent token buckets keyed by string, sharing one :class:`BucketSpec`."""

    def __init__(self, spec: BucketSpec) -> None:
        if not isinstance(spec, BucketSpec):
            raise TypeError(f"spec must be a BucketSpec, got {type(spec).__name__}")
        self._spec = spec
        self._states: dict[str, BucketState] = {}

    @property
    def spec(self) -> BucketSpec:
        return self._spec

    def keys(self) -> list[str]:
        """Known keys in sorted order."""
        return sorted(self._states)

    def state(self, key: str) -> BucketState | None:
        """Stored state for ``key`` (not refilled), or ``None`` if unseen."""
        _check_key(key)
        return self._states.get(key)

    def available(self, key: str, now: int) -> Fraction:
        """Tokens available for ``key`` at tick ``now``.  Does not mutate state."""
        _check_key(key)
        _check_int("now", now, 0)
        return self._refilled(key, now)

    def wait_time(self, key: str, cost: int, now: int) -> int:
        """Ticks to wait from ``now`` until ``cost`` tokens are available.

        Returns 0 when the request would be allowed now.  Does not mutate state.
        """
        _check_key(key)
        _check_int("now", now, 0)
        cost = self._check_cost(cost)
        tokens = self._refilled(key, now)
        return self._ticks_until(tokens, cost)

    def try_acquire(self, key: str, now: int, cost: int = 1) -> AcquireResult:
        """Refill ``key`` to tick ``now`` and take ``cost`` tokens if available."""
        _check_key(key)
        cost = self._check_cost(cost)
        _check_int("now", now, 0)
        tokens = self._refilled(key, now)
        allowed = tokens >= cost
        if allowed:
            tokens -= cost
        self._states[key] = BucketState(tokens=tokens, updated_at=now)
        retry_after = 0 if allowed else self._ticks_until(tokens, cost)
        return AcquireResult(allowed=allowed, remaining=tokens, retry_after=retry_after)

    # -- internals -------------------------------------------------------

    def _check_cost(self, cost: object) -> int:
        checked = _check_int("cost", cost, 1)
        if checked > self._spec.capacity:
            raise ValueError(
                f"cost {checked} exceeds burst capacity {self._spec.capacity}"
            )
        return checked

    def _refilled(self, key: str, now: int) -> Fraction:
        state = self._states.get(key)
        if state is None:
            return Fraction(self._spec.capacity)
        if now < state.updated_at:
            raise ValueError(
                f"clock moved backwards for key {key!r}: "
                f"now={now} < last update {state.updated_at}"
            )
        accrued = state.tokens + (now - state.updated_at) * self._spec.rate
        return min(Fraction(self._spec.capacity), accrued)

    def _ticks_until(self, tokens: Fraction, cost: int) -> int:
        if tokens >= cost:
            return 0
        missing = Fraction(cost) - tokens
        return math.ceil(missing / self._spec.rate)


def replay(spec: BucketSpec, requests: Sequence[Request]) -> list[Decision]:
    """Apply ``requests`` to a fresh limiter in deterministic order.

    Requests are processed sorted by ``(now, input position)``, so equal ticks
    keep their input order.  Every element must be a :class:`Request`.
    """
    if not isinstance(requests, (list, tuple)):
        raise TypeError(
            f"requests must be a list or tuple, got {type(requests).__name__}"
        )
    for index, item in enumerate(requests):
        if not isinstance(item, Request):
            raise TypeError(
                f"requests[{index}] must be a Request, got {type(item).__name__}"
            )
    bucket = MultiKeyTokenBucket(spec)
    order = sorted(range(len(requests)), key=lambda i: (requests[i].now, i))
    decisions: list[Decision] = []
    for i in order:
        req = requests[i]
        result = bucket.try_acquire(req.key, req.now, req.cost)
        decisions.append(
            Decision(
                key=req.key,
                cost=req.cost,
                now=req.now,
                allowed=result.allowed,
                remaining=result.remaining,
                retry_after=result.retry_after,
            )
        )
    return decisions
