"""Deterministic multi-key token bucket rate limiter (variant d29a-061).

Every bucket holds at most ``BucketPolicy.capacity`` tokens, which is the
burst ceiling.  Tokens refill in whole periods: every ``refill_period`` ticks
the bucket gains ``refill_tokens`` tokens, capped at the ceiling.  Time is an
abstract integer tick supplied by the caller, and all arithmetic is integer
arithmetic, so identical inputs always produce identical results.

Public API:

* :class:`BucketPolicy` - validated limits shared by all keys of a limiter.
* :class:`TokenRequest` - one ``(key, now, cost)`` record for batch use.
* :class:`AcquireResult` - outcome of one acquire, including the wait estimate.
* :class:`TokenBucketLimiter` - keeps one bucket per key.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "VARIANT",
    "AcquireResult",
    "BucketPolicy",
    "BucketState",
    "TokenBucketLimiter",
    "TokenRequest",
    "refill",
    "wait_ticks",
]

VARIANT = "d29a-061"


def _check_int(name: str, value: object, minimum: int) -> int:
    """Return *value* if it is a real int (not bool) that is >= *minimum*."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, not {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty str")
    return key


@dataclass(frozen=True)
class BucketPolicy:
    """Limits for a bucket.

    ``capacity`` is the burst ceiling (maximum stored tokens, and the largest
    single cost that can ever succeed).  ``refill_tokens`` tokens are added
    every ``refill_period`` ticks.
    """

    capacity: int
    refill_tokens: int
    refill_period: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_tokens", self.refill_tokens, 1)
        _check_int("refill_period", self.refill_period, 1)


@dataclass(frozen=True)
class BucketState:
    """Stored bucket contents: ``tokens`` available as of tick ``last_tick``."""

    tokens: int
    last_tick: int

    def __post_init__(self) -> None:
        _check_int("tokens", self.tokens, 0)
        _check_int("last_tick", self.last_tick, 0)


@dataclass(frozen=True)
class TokenRequest:
    """One acquire record: take ``cost`` tokens from ``key`` at tick ``now``."""

    key: str
    now: int
    cost: int = 1

    def __post_init__(self) -> None:
        _check_key(self.key)
        _check_int("now", self.now, 0)
        _check_int("cost", self.cost, 1)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of an acquire.

    ``retry_after`` is 0 when allowed; otherwise it is the number of ticks
    after ``now`` at which the requested cost is guaranteed to be available.
    """

    key: str
    allowed: bool
    tokens_remaining: int
    retry_after: int


def refill(policy: BucketPolicy, state: BucketState, now: int) -> BucketState:
    """Return the bucket state after refilling up to tick *now*.

    Whole elapsed periods are credited; partial periods carry over.  Once the
    bucket reaches its ceiling the progress clock restarts at *now*.
    """
    _check_policy(policy)
    _check_state(state)
    _check_int("now", now, 0)
    if now < state.last_tick:
        raise ValueError(
            f"now ({now}) is earlier than the bucket clock ({state.last_tick})"
        )
    periods = (now - state.last_tick) // policy.refill_period
    tokens = min(policy.capacity, state.tokens + periods * policy.refill_tokens)
    if tokens >= policy.capacity:
        return BucketState(tokens=policy.capacity, last_tick=now)
    return BucketState(
        tokens=tokens,
        last_tick=state.last_tick + periods * policy.refill_period,
    )


def wait_ticks(policy: BucketPolicy, state: BucketState, now: int, cost: int) -> int:
    """Ticks after *now* until *cost* tokens are available; 0 if already available.

    Raises ValueError when *cost* exceeds the burst ceiling, because such a
    request can never succeed.
    """
    _check_policy(policy)
    _check_state(state)
    _check_int("now", now, 0)
    _check_int("cost", cost, 1)
    if cost > policy.capacity:
        raise ValueError(
            f"cost ({cost}) exceeds the burst ceiling ({policy.capacity})"
        )
    current = refill(policy, state, now)
    if current.tokens >= cost:
        return 0
    needed = cost - current.tokens
    refills = -(-needed // policy.refill_tokens)  # ceiling division
    ready_at = current.last_tick + refills * policy.refill_period
    return ready_at - now


def _check_policy(policy: object) -> None:
    if not isinstance(policy, BucketPolicy):
        raise TypeError(
            f"policy must be a BucketPolicy, not {type(policy).__name__}"
        )


def _check_state(state: object) -> None:
    if not isinstance(state, BucketState):
        raise TypeError(f"state must be a BucketState, not {type(state).__name__}")


@dataclass
class TokenBucketLimiter:
    """Multi-key token bucket limiter sharing one :class:`BucketPolicy`.

    Each key starts full.  A key's clock must not move backwards: an acquire
    or query with ``now`` earlier than that key's last observed tick raises
    ``ValueError``.
    """

    policy: BucketPolicy
    _buckets: Dict[str, BucketState] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        _check_policy(self.policy)

    def keys(self) -> Tuple[str, ...]:
        """Known keys in sorted order."""
        return tuple(sorted(self._buckets))

    def state(self, key: str) -> Optional[BucketState]:
        """Stored state for *key*, or None if the key was never seen."""
        _check_key(key)
        return self._buckets.get(key)

    def _current(self, key: str, now: int) -> BucketState:
        _check_key(key)
        _check_int("now", now, 0)
        stored = self._buckets.get(key)
        if stored is None:
            return BucketState(tokens=self.policy.capacity, last_tick=now)
        return refill(self.policy, stored, now)

    def available(self, key: str, now: int) -> int:
        """Tokens available to *key* at tick *now* (does not consume)."""
        return self._current(key, now).tokens

    def wait_time(self, key: str, now: int, cost: int = 1) -> int:
        """Ticks until *cost* tokens are available to *key*; does not consume."""
        _check_key(key)
        _check_int("now", now, 0)
        _check_int("cost", cost, 1)
        stored = self._buckets.get(key)
        if stored is None:
            stored = BucketState(tokens=self.policy.capacity, last_tick=now)
        return wait_ticks(self.policy, stored, now, cost)

    def acquire(self, key: str, now: int, cost: int = 1) -> AcquireResult:
        """Try to take *cost* tokens from *key* at tick *now*.

        The refreshed bucket is stored whether or not the request succeeds.
        """
        _check_key(key)
        _check_int("now", now, 0)
        _check_int("cost", cost, 1)
        if cost > self.policy.capacity:
            raise ValueError(
                f"cost ({cost}) exceeds the burst ceiling ({self.policy.capacity})"
            )
        current = self._current(key, now)
        if current.tokens >= cost:
            tokens = current.tokens - cost
            self._buckets[key] = BucketState(tokens=tokens, last_tick=current.last_tick)
            return AcquireResult(key=key, allowed=True, tokens_remaining=tokens, retry_after=0)
        self._buckets[key] = current
        retry = wait_ticks(self.policy, current, now, cost)
        return AcquireResult(
            key=key, allowed=False, tokens_remaining=current.tokens, retry_after=retry
        )

    def acquire_batch(self, requests: Sequence[TokenRequest]) -> Tuple[AcquireResult, ...]:
        """Apply *requests* in the given order and return results in that order.

        The batch is applied to a copy first, so if any record is rejected
        (wrong type, cost above the ceiling, or a clock running backwards) no
        bucket is changed.
        """
        if isinstance(requests, (str, bytes)) or not isinstance(requests, (list, tuple)):
            raise TypeError("requests must be a list or tuple of TokenRequest")
        for index, item in enumerate(requests):
            if not isinstance(item, TokenRequest):
                raise TypeError(
                    f"requests[{index}] must be a TokenRequest, not {type(item).__name__}"
                )
            if item.cost > self.policy.capacity:
                raise ValueError(
                    f"requests[{index}] cost ({item.cost}) exceeds the burst ceiling "
                    f"({self.policy.capacity})"
                )
        trial = TokenBucketLimiter(self.policy)
        trial._buckets = dict(self._buckets)
        results = tuple(trial.acquire(r.key, r.now, r.cost) for r in requests)
        self._buckets = trial._buckets
        return results

    def reset(self, key: str) -> None:
        """Forget *key*; its next use starts with a full bucket."""
        _check_key(key)
        self._buckets.pop(key, None)
