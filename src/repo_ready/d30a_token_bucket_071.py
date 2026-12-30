"""Deterministic multi-key token bucket rate limiter (variant d30a-071).

Pure standard library.  Every key owns an independent bucket that starts full
at ``burst`` tokens and refills continuously at ``rate`` tokens per second,
never exceeding ``burst`` (the burst ceiling).  Time is never read from the
system clock: every call receives an explicit ``now`` in seconds, so the
behaviour is fully reproducible.

Public API:

- :class:`BucketPolicy`: validated ``rate`` (> 0) and ``burst`` (> 0).
- :class:`AcquireResult`: outcome of :meth:`MultiKeyTokenBucket.try_acquire`.
- :class:`MultiKeyTokenBucket`: the limiter, keyed by non-empty strings.
- :func:`refill_tokens`, :func:`wait_seconds`: the pure refill math.

Invalid arguments raise ``TypeError`` when the type is wrong (including
``bool``) and ``ValueError`` when the value is out of range, non-finite, or
too large to represent.  A cost larger than the burst ceiling can never be
granted and is rejected with ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "AcquireResult",
    "BucketPolicy",
    "BucketState",
    "MultiKeyTokenBucket",
    "refill_tokens",
    "wait_seconds",
]


def _number(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(name: str, value: object) -> float:
    number = _number(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be greater than 0")
    return number


def _non_negative(name: str, value: object) -> float:
    number = _number(name, value)
    if number < 0.0:
        raise ValueError(f"{name} must not be negative")
    return number


def _checked_result(name: str, value: float) -> float:
    """Reject arithmetic results that overflowed to infinity or NaN."""
    if not math.isfinite(value):
        raise ValueError(f"{name} is out of the representable range")
    return value


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, not {type(value).__name__}")
    if not value:
        raise ValueError("key must be a non-empty string")
    return value


@dataclass(frozen=True)
class BucketPolicy:
    """Refill ``rate`` in tokens per second and the ``burst`` ceiling in tokens."""

    rate: float
    burst: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "rate", _positive("rate", self.rate))
        object.__setattr__(self, "burst", _positive("burst", self.burst))


@dataclass(frozen=True)
class BucketState:
    """Tokens left in one bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _non_negative("tokens", self.tokens))
        object.__setattr__(self, "updated_at", _number("updated_at", self.updated_at))


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``remaining`` is the number of tokens left after the attempt.
    ``retry_after`` is ``0.0`` when allowed, otherwise the seconds to wait
    before ``cost`` tokens are available.
    """

    key: str
    allowed: bool
    cost: float
    remaining: float
    retry_after: float


def refill_tokens(tokens: float, elapsed: float, policy: BucketPolicy) -> float:
    """Tokens after ``elapsed`` seconds of refill, capped at ``policy.burst``."""
    tokens = _non_negative("tokens", tokens)
    elapsed = _non_negative("elapsed", elapsed)
    if not isinstance(policy, BucketPolicy):
        raise TypeError("policy must be a BucketPolicy")
    grown = _checked_result("tokens", tokens + _checked_result("refill", elapsed * policy.rate))
    return min(policy.burst, grown)


def wait_seconds(tokens: float, cost: float, policy: BucketPolicy) -> float:
    """Seconds of refill needed for ``tokens`` to reach ``cost``; ``0.0`` if already there."""
    tokens = _non_negative("tokens", tokens)
    cost = _positive("cost", cost)
    if not isinstance(policy, BucketPolicy):
        raise TypeError("policy must be a BucketPolicy")
    if cost > policy.burst:
        raise ValueError("cost exceeds the burst ceiling and can never be granted")
    if tokens >= cost:
        return 0.0
    return _checked_result("wait", (cost - tokens) / policy.rate)


@dataclass
class MultiKeyTokenBucket:
    """Independent token buckets, one per key, sharing a single policy."""

    policy: BucketPolicy
    _states: dict[str, BucketState] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.policy, BucketPolicy):
            raise TypeError("policy must be a BucketPolicy")

    def _projected(self, key: str, now: float) -> float:
        """Tokens available for ``key`` at ``now`` without storing anything."""
        state = self._states.get(key)
        if state is None:
            return self.policy.burst
        if now < state.updated_at:
            raise ValueError(
                f"now ({now}) is earlier than the last update ({state.updated_at}) for key {key!r}"
            )
        return refill_tokens(state.tokens, now - state.updated_at, self.policy)

    def try_acquire(self, key: object, now: object, cost: object = 1) -> AcquireResult:
        """Take ``cost`` tokens for ``key`` at time ``now`` when enough are available."""
        key = _key(key)
        now = _number("now", now)
        cost = _positive("cost", cost)
        if cost > self.policy.burst:
            raise ValueError("cost exceeds the burst ceiling and can never be granted")
        tokens = self._projected(key, now)
        if tokens >= cost:
            remaining = tokens - cost
            self._states[key] = BucketState(tokens=remaining, updated_at=now)
            return AcquireResult(key, True, cost, remaining, 0.0)
        self._states[key] = BucketState(tokens=tokens, updated_at=now)
        wait = wait_seconds(tokens, cost, self.policy)
        return AcquireResult(key, False, cost, tokens, wait)

    def available(self, key: object, now: object) -> float:
        """Tokens ``key`` would have at ``now``; does not consume or record anything."""
        key = _key(key)
        now = _number("now", now)
        return self._projected(key, now)

    def wait_time(self, key: object, now: object, cost: object = 1) -> float:
        """Seconds until ``cost`` tokens are available for ``key``; does not consume."""
        key = _key(key)
        now = _number("now", now)
        cost = _positive("cost", cost)
        if cost > self.policy.burst:
            raise ValueError("cost exceeds the burst ceiling and can never be granted")
        return wait_seconds(self._projected(key, now), cost, self.policy)

    def keys(self) -> tuple[str, ...]:
        """Keys that have recorded state, in sorted order."""
        return tuple(sorted(self._states))

    def reset(self, key: object | None = None) -> None:
        """Forget one key's state, or every key's state when ``key`` is ``None``."""
        if key is None:
            self._states.clear()
            return
        self._states.pop(_key(key), None)
