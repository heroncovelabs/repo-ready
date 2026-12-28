"""Deterministic multi-key token bucket rate limiter (variant d28f-001).

Each key owns an independent bucket that starts full.  A bucket holds at most
``capacity`` tokens, which is also its burst ceiling: no amount of idle time
lets it accumulate more.  Tokens refill continuously at ``refill_per_second``.

Time is never read from the wall clock.  Every operation takes an explicit
``now`` in seconds, so identical inputs always produce identical outputs.  A
bucket's clock must not move backwards; a ``now`` earlier than the last
observation for that key is rejected.

Errors:

* ``TypeError`` for a value of the wrong type (including ``bool`` where a
  number is expected, and non-sequence batch records).
* ``ValueError`` for a right-typed value that is out of range, non-finite,
  too large to represent as a float, empty, or a clock that went backwards.

Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "AcquireResult",
    "BucketSnapshot",
    "BucketSpec",
    "MultiKeyTokenBucket",
    "refill_tokens",
    "time_until_available",
]

Number = Union[int, float]


def _as_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _as_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _as_key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError("key must be a non-empty str")
    return value


@dataclass(frozen=True)
class BucketSpec:
    """Limits for one bucket.

    ``capacity`` is the burst ceiling in tokens (int >= 1).
    ``refill_per_second`` is the steady refill rate (finite, > 0).
    """

    capacity: int
    refill_per_second: float

    def __post_init__(self) -> None:
        _as_int("capacity", self.capacity, 1)
        rate = _as_finite_float("refill_per_second", self.refill_per_second)
        if rate <= 0.0:
            raise ValueError("refill_per_second must be > 0")
        object.__setattr__(self, "refill_per_second", rate)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``retry_after`` is 0.0 when allowed, otherwise the seconds until the
    requested cost would be available.
    """

    key: str
    allowed: bool
    cost: int
    remaining: float
    retry_after: float


@dataclass(frozen=True)
class BucketSnapshot:
    """Read-only view of one bucket at a given time."""

    key: str
    tokens: float
    capacity: int
    refill_per_second: float


@dataclass
class _BucketState:
    spec: BucketSpec
    tokens: float
    updated_at: float


def refill_tokens(
    tokens: Number,
    elapsed: Number,
    spec: BucketSpec,
) -> float:
    """Return the token count after ``elapsed`` seconds of refill, capped at capacity."""
    if not isinstance(spec, BucketSpec):
        raise TypeError(f"spec must be a BucketSpec, got {type(spec).__name__}")
    current = _as_finite_float("tokens", tokens)
    seconds = _as_finite_float("elapsed", elapsed)
    if current < 0.0:
        raise ValueError("tokens must be >= 0")
    if seconds < 0.0:
        raise ValueError("elapsed must be >= 0")
    return min(float(spec.capacity), current + seconds * spec.refill_per_second)


def time_until_available(tokens: Number, cost: int, spec: BucketSpec) -> float:
    """Seconds until ``cost`` tokens are available, starting from ``tokens``.

    Returns 0.0 when enough tokens are already present.  Raises ``ValueError``
    when ``cost`` exceeds ``spec.capacity``, since no amount of waiting can
    satisfy such a request.
    """
    if not isinstance(spec, BucketSpec):
        raise TypeError(f"spec must be a BucketSpec, got {type(spec).__name__}")
    current = _as_finite_float("tokens", tokens)
    if current < 0.0:
        raise ValueError("tokens must be >= 0")
    needed = _as_int("cost", cost, 1)
    if needed > spec.capacity:
        raise ValueError(f"cost {needed} exceeds capacity {spec.capacity}")
    if current >= needed:
        return 0.0
    return (needed - current) / spec.refill_per_second


@dataclass
class MultiKeyTokenBucket:
    """Independent token buckets keyed by string.

    ``default`` applies to every key without an entry in ``overrides``.
    New buckets start full.
    """

    default: BucketSpec
    overrides: Mapping[str, BucketSpec] | None = None
    _specs: dict[str, BucketSpec] = field(init=False, repr=False)
    _states: dict[str, _BucketState] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.default, BucketSpec):
            raise TypeError(
                f"default must be a BucketSpec, got {type(self.default).__name__}"
            )
        specs: dict[str, BucketSpec] = {}
        if self.overrides is not None:
            if not isinstance(self.overrides, Mapping):
                raise TypeError(
                    f"overrides must be a Mapping, got {type(self.overrides).__name__}"
                )
            for key, spec in self.overrides.items():
                checked_key = _as_key(key)
                if not isinstance(spec, BucketSpec):
                    raise TypeError(
                        f"override for {checked_key!r} must be a BucketSpec, "
                        f"got {type(spec).__name__}"
                    )
                specs[checked_key] = spec
        self._specs = specs
        self._states = {}

    def spec_for(self, key: str) -> BucketSpec:
        """Return the limits that apply to ``key``."""
        checked = _as_key(key)
        return self._specs.get(checked, self.default)

    def _refreshed(self, key: str, now: Number) -> _BucketState:
        checked = _as_key(key)
        clock = _as_finite_float("now", now)
        spec = self.spec_for(checked)
        state = self._states.get(checked)
        if state is None:
            state = _BucketState(spec=spec, tokens=float(spec.capacity), updated_at=clock)
            self._states[checked] = state
            return state
        if clock < state.updated_at:
            raise ValueError(
                f"now ({clock}) is earlier than last observation ({state.updated_at}) for key {checked!r}"
            )
        state.tokens = refill_tokens(state.tokens, clock - state.updated_at, state.spec)
        state.updated_at = clock
        return state

    def available(self, key: str, now: Number) -> float:
        """Tokens available for ``key`` at ``now``, after refill (advances the bucket clock)."""
        return self._refreshed(key, now).tokens

    def wait_time(self, key: str, cost: int, now: Number) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available for ``key``."""
        state = self._refreshed(key, now)
        return time_until_available(state.tokens, cost, state.spec)

    def try_acquire(self, key: str, cost: int = 1, *, now: Number) -> AcquireResult:
        """Consume ``cost`` tokens for ``key`` if available; otherwise deny without consuming."""
        checked = _as_key(key)
        amount = _as_int("cost", cost, 1)
        spec = self.spec_for(checked)
        if amount > spec.capacity:
            raise ValueError(f"cost {amount} exceeds capacity {spec.capacity}")
        state = self._refreshed(checked, now)
        wait = time_until_available(state.tokens, amount, state.spec)
        if wait == 0.0:
            state.tokens -= amount
            return AcquireResult(checked, True, amount, state.tokens, 0.0)
        return AcquireResult(checked, False, amount, state.tokens, wait)

    def acquire_batch(
        self,
        requests: Iterable[tuple[str, int]],
        *,
        now: Number,
    ) -> tuple[AcquireResult, ...]:
        """Process ``(key, cost)`` records in the given order at the same ``now``.

        Every record is validated before any bucket is touched, so a malformed
        record leaves all state unchanged.
        """
        if isinstance(requests, (str, bytes)) or not isinstance(requests, Iterable):
            raise TypeError("requests must be an iterable of (key, cost) records")
        checked: list[tuple[str, int]] = []
        for index, record in enumerate(requests):
            if not isinstance(record, (tuple, list)) or len(record) != 2:
                raise TypeError(f"record {index} must be a (key, cost) pair")
            key, cost = record
            checked.append((_as_key(key), _as_int("cost", cost, 1)))
        clock = _as_finite_float("now", now)
        for key, cost in checked:
            spec = self.spec_for(key)
            if cost > spec.capacity:
                raise ValueError(f"cost {cost} for key {key!r} exceeds capacity {spec.capacity}")
        return tuple(self.try_acquire(key, cost, now=clock) for key, cost in checked)

    def snapshot(self, now: Number) -> tuple[BucketSnapshot, ...]:
        """Refilled view of every known bucket, sorted by key for stable ordering."""
        clock = _as_finite_float("now", now)
        rows = []
        for key in sorted(self._states):
            state = self._refreshed(key, clock)
            rows.append(
                BucketSnapshot(
                    key=key,
                    tokens=state.tokens,
                    capacity=state.spec.capacity,
                    refill_per_second=state.spec.refill_per_second,
                )
            )
        return tuple(rows)
