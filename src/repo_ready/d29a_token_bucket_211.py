"""Deterministic multi-key token bucket rate limiter (variant d29a-211).

Pure standard library.  Time is an integer tick count supplied by the caller
(for example milliseconds), so the limiter never reads a clock and every
result is reproducible.

Model
-----
A :class:`BucketPolicy` sets three integers:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_amount``: tokens added per ``refill_period`` ticks;
- ``refill_period``: the length of one refill period in ticks.

Refill is exact integer math.  Internally a bucket holds ``units`` where one
token equals ``refill_period`` units and one tick adds ``refill_amount`` units,
so fractional refill is never rounded away.  Buckets start full.

:class:`MultiKeyTokenBucket` keeps one bucket per key.  Each key's clock must
not move backwards.  :meth:`MultiKeyTokenBucket.acquire` consumes tokens if
enough are available, and otherwise reports the ticks to wait.
:meth:`MultiKeyTokenBucket.estimate_wait` answers the same question without
consuming anything.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "AcquireResult",
    "BucketPolicy",
    "BucketState",
    "KeySnapshot",
    "MultiKeyTokenBucket",
    "refill_state",
]


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty str")
    return key


@dataclass(frozen=True)
class BucketPolicy:
    """Burst ceiling and refill rate of one bucket."""

    capacity: int
    refill_amount: int
    refill_period: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_amount", self.refill_amount, 1)
        _check_int("refill_period", self.refill_period, 1)

    @property
    def capacity_units(self) -> int:
        return self.capacity * self.refill_period


@dataclass(frozen=True)
class BucketState:
    """Bucket contents at ``last_tick``, in units of 1/refill_period token."""

    units: int
    last_tick: int

    def __post_init__(self) -> None:
        _check_int("units", self.units, 0)
        _check_int("last_tick", self.last_tick, 0)

    def tokens(self, policy: BucketPolicy) -> int:
        """Whole tokens available under ``policy``."""
        return self.units // policy.refill_period


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one :meth:`MultiKeyTokenBucket.acquire` call.

    ``retry_after`` is the number of ticks to wait before the request would
    succeed, and is 0 when ``allowed`` is true.
    """

    key: str
    allowed: bool
    cost: int
    tokens_remaining: int
    retry_after: int


@dataclass(frozen=True)
class KeySnapshot:
    """Read-only view of one key's bucket."""

    key: str
    tokens: int
    last_tick: int


def refill_state(state: BucketState, policy: BucketPolicy, now: int) -> BucketState:
    """Return ``state`` advanced to tick ``now``, capped at the burst ceiling.

    Raises ValueError if ``now`` is before ``state.last_tick``.
    """
    if not isinstance(state, BucketState):
        raise TypeError(f"state must be a BucketState, got {type(state).__name__}")
    if not isinstance(policy, BucketPolicy):
        raise TypeError(f"policy must be a BucketPolicy, got {type(policy).__name__}")
    _check_int("now", now, 0)
    if now < state.last_tick:
        raise ValueError(
            f"now ({now}) is before the bucket's last tick ({state.last_tick})"
        )
    if now == state.last_tick:
        return state
    added = (now - state.last_tick) * policy.refill_amount
    units = min(policy.capacity_units, state.units + added)
    return BucketState(units=units, last_tick=now)


def _wait_ticks(units: int, need: int, refill_amount: int) -> int:
    """Ticks until ``units`` reaches ``need`` (ceiling division, 0 if met)."""
    if units >= need:
        return 0
    return -(-(need - units) // refill_amount)


@dataclass
class MultiKeyTokenBucket:
    """Rate limiter holding one token bucket per key.

    ``default_policy`` applies to every key unless ``overrides`` maps that key
    to its own :class:`BucketPolicy`.  Buckets are created full on first use.
    """

    default_policy: BucketPolicy
    overrides: Mapping[str, BucketPolicy] = field(default_factory=dict)
    _states: dict[str, BucketState] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.default_policy, BucketPolicy):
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
            if not isinstance(policy, BucketPolicy):
                raise TypeError(
                    f"override for {key!r} must be a BucketPolicy, "
                    f"got {type(policy).__name__}"
                )
            checked[key] = policy
        self.overrides = dict(sorted(checked.items()))

    def policy_for(self, key: str) -> BucketPolicy:
        """Return the policy governing ``key``."""
        _check_key(key)
        return self.overrides.get(key, self.default_policy)

    def _current(self, key: str, now: int) -> tuple[BucketPolicy, BucketState]:
        policy = self.policy_for(key)
        _check_int("now", now, 0)
        state = self._states.get(key)
        if state is None:
            state = BucketState(units=policy.capacity_units, last_tick=now)
        else:
            state = refill_state(state, policy, now)
        return policy, state

    @staticmethod
    def _check_cost(cost: object, policy: BucketPolicy) -> int:
        _check_int("cost", cost, 1)
        if cost > policy.capacity:  # type: ignore[operator]
            raise ValueError(
                f"cost {cost} exceeds the burst capacity {policy.capacity}; "
                "such a request can never be allowed"
            )
        return cost  # type: ignore[return-value]

    def acquire(self, key: str, now: int, cost: int = 1) -> AcquireResult:
        """Consume ``cost`` tokens from ``key`` at tick ``now`` if available.

        When the bucket is short, nothing is consumed and ``retry_after``
        gives the ticks to wait.  The bucket is still refilled to ``now``.
        """
        policy, state = self._current(key, now)
        cost = self._check_cost(cost, policy)
        need = cost * policy.refill_period
        if state.units >= need:
            state = BucketState(units=state.units - need, last_tick=state.last_tick)
            retry_after = 0
            allowed = True
        else:
            retry_after = _wait_ticks(state.units, need, policy.refill_amount)
            allowed = False
        self._states[key] = state
        return AcquireResult(
            key=key,
            allowed=allowed,
            cost=cost,
            tokens_remaining=state.tokens(policy),
            retry_after=retry_after,
        )

    def estimate_wait(self, key: str, now: int, cost: int = 1) -> int:
        """Ticks from ``now`` until ``cost`` tokens are available; 0 if now.

        Does not consume tokens or change stored state.
        """
        policy, state = self._current(key, now)
        cost = self._check_cost(cost, policy)
        return _wait_ticks(state.units, cost * policy.refill_period, policy.refill_amount)

    def snapshot(self, now: int) -> tuple[KeySnapshot, ...]:
        """Tokens of every known key at tick ``now``, sorted by key."""
        _check_int("now", now, 0)
        out: list[KeySnapshot] = []
        for key in sorted(self._states):
            policy = self.policy_for(key)
            state = refill_state(self._states[key], policy, now)
            out.append(KeySnapshot(key=key, tokens=state.tokens(policy), last_tick=state.last_tick))
        return tuple(out)
