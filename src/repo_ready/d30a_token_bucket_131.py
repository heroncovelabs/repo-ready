"""Deterministic multi-key token bucket rate limiter with burst ceilings.

Pure standard library.  Time is an integer tick count supplied by the caller
(for example milliseconds), so no wall clock is read and results are
reproducible.  Refill uses exact :class:`fractions.Fraction` arithmetic, so no
floating-point drift accumulates.

- :class:`BucketPolicy` describes one bucket: ``capacity`` is the burst ceiling
  (maximum tokens held), and ``refill_amount`` tokens are added every
  ``refill_period`` ticks.
- :class:`MultiKeyTokenBucket` keeps one bucket per string key, created full on
  first use, with optional per-key policy overrides.
- :meth:`MultiKeyTokenBucket.try_acquire` consumes tokens when enough are
  available and otherwise reports how many ticks to wait.
- :meth:`MultiKeyTokenBucket.wait_time` estimates that wait without consuming.
- :meth:`MultiKeyTokenBucket.snapshot` lists bucket states sorted by key.

Invalid arguments raise :class:`TypeError` (wrong type) or :class:`ValueError`
(wrong value).  Time must never move backwards for a given key.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "AcquireResult",
    "BucketPolicy",
    "BucketSnapshot",
    "MultiKeyTokenBucket",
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
    if not key:
        raise ValueError("key must be a non-empty str")
    return key


@dataclass(frozen=True)
class BucketPolicy:
    """Limits for one bucket.

    ``capacity`` is the burst ceiling; ``refill_amount`` tokens are added every
    ``refill_period`` ticks, never exceeding ``capacity``.
    """

    capacity: int
    refill_amount: int
    refill_period: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_amount", self.refill_amount, 1)
        _check_int("refill_period", self.refill_period, 1)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`MultiKeyTokenBucket.try_acquire`.

    ``remaining`` is the whole tokens left after the call; ``retry_after`` is the
    number of ticks to wait before the requested cost is available (0 when
    allowed).
    """

    key: str
    allowed: bool
    remaining: int
    retry_after: int


@dataclass(frozen=True)
class BucketSnapshot:
    """Read-only view of one bucket, with tokens refilled up to ``now``."""

    key: str
    tokens: Fraction
    available: int
    capacity: int
    updated_at: int


@dataclass
class _BucketState:
    policy: BucketPolicy
    tokens: Fraction
    updated_at: int


@dataclass
class MultiKeyTokenBucket:
    """Rate limiter holding one token bucket per key.

    ``default_policy`` applies to every key without an entry in ``overrides``.
    """

    default_policy: BucketPolicy
    overrides: Mapping[str, BucketPolicy] = field(default_factory=dict)
    _states: dict[str, _BucketState] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.default_policy) is not BucketPolicy:
            raise TypeError(
                "default_policy must be a BucketPolicy, "
                f"got {type(self.default_policy).__name__}"
            )
        if not isinstance(self.overrides, Mapping):
            raise TypeError(
                f"overrides must be a Mapping, got {type(self.overrides).__name__}"
            )
        checked: dict[str, BucketPolicy] = {}
        for key, policy in self.overrides.items():
            _check_key(key)
            if type(policy) is not BucketPolicy:
                raise TypeError(
                    f"override for {key!r} must be a BucketPolicy, "
                    f"got {type(policy).__name__}"
                )
            checked[key] = policy
        self.overrides = dict(sorted(checked.items()))

    def policy_for(self, key: str) -> BucketPolicy:
        """Return the policy that applies to ``key``."""
        _check_key(key)
        return self.overrides.get(key, self.default_policy)

    def _refilled(self, key: str, now: int) -> _BucketState:
        _check_key(key)
        _check_int("now", now, 0)
        state = self._states.get(key)
        if state is None:
            policy = self.policy_for(key)
            state = _BucketState(
                policy=policy, tokens=Fraction(policy.capacity), updated_at=now
            )
            self._states[key] = state
            return state
        if now < state.updated_at:
            raise ValueError(
                f"now must not move backwards for key {key!r}: "
                f"{now} < {state.updated_at}"
            )
        policy = state.policy
        elapsed = now - state.updated_at
        if elapsed:
            gained = Fraction(elapsed * policy.refill_amount, policy.refill_period)
            state.tokens = min(Fraction(policy.capacity), state.tokens + gained)
            state.updated_at = now
        return state

    @staticmethod
    def _check_cost(cost: object, capacity: int) -> int:
        _check_int("cost", cost, 1)
        if cost > capacity:
            raise ValueError(f"cost {cost} exceeds capacity {capacity}")
        return cost

    @staticmethod
    def _wait_for(state: _BucketState, cost: int) -> int:
        deficit = cost - state.tokens
        if deficit <= 0:
            return 0
        policy = state.policy
        ticks = deficit * policy.refill_period / policy.refill_amount
        # Ceiling division on an exact Fraction.
        return -(-ticks.numerator // ticks.denominator)

    def available(self, key: str, now: int) -> int:
        """Whole tokens available for ``key`` at tick ``now``."""
        state = self._refilled(key, now)
        return state.tokens.numerator // state.tokens.denominator

    def wait_time(self, key: str, now: int, cost: int = 1) -> int:
        """Ticks until ``cost`` tokens are available for ``key``; no consumption."""
        state = self._refilled(key, now)
        self._check_cost(cost, state.policy.capacity)
        return self._wait_for(state, cost)

    def try_acquire(self, key: str, now: int, cost: int = 1) -> AcquireResult:
        """Consume ``cost`` tokens if available; otherwise leave the bucket unchanged."""
        state = self._refilled(key, now)
        self._check_cost(cost, state.policy.capacity)
        wait = self._wait_for(state, cost)
        if wait == 0:
            state.tokens -= cost
            allowed = True
        else:
            allowed = False
        remaining = state.tokens.numerator // state.tokens.denominator
        return AcquireResult(
            key=key, allowed=allowed, remaining=remaining, retry_after=wait
        )

    def snapshot(self, now: int) -> tuple[BucketSnapshot, ...]:
        """States of every known bucket, refilled to ``now``, sorted by key."""
        _check_int("now", now, 0)
        out = []
        for key in sorted(self._states):
            state = self._refilled(key, now)
            out.append(
                BucketSnapshot(
                    key=key,
                    tokens=state.tokens,
                    available=state.tokens.numerator // state.tokens.denominator,
                    capacity=state.policy.capacity,
                    updated_at=state.updated_at,
                )
            )
        return tuple(out)
