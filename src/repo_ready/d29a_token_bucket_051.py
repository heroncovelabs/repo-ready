"""Deterministic multi-key token bucket rate limiter (variant d29a-051).

Pure standard library.  Time is always injected by the caller as a number of
seconds on any monotonic clock, so results never depend on the wall clock.

- :class:`BucketSpec` describes one limit: ``rate_per_second`` (tokens added
  per second) and ``burst`` (the bucket capacity, i.e. the burst ceiling).
- :class:`BucketState` is the immutable token count and the time it was last
  refilled.
- :func:`refill` applies the refill math, capped at ``burst``.
- :func:`try_acquire` consumes ``cost`` tokens when available.
- :func:`wait_time` estimates the seconds until ``cost`` tokens are available.
- :class:`MultiKeyTokenBucket` keeps one independent bucket per string key.

Invalid arguments raise :class:`TypeError` when the type is wrong and
:class:`ValueError` when the value is out of range.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real

__all__ = [
    "AcquireResult",
    "BucketSpec",
    "BucketState",
    "MultiKeyTokenBucket",
    "refill",
    "try_acquire",
    "wait_time",
]


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be represented") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _check_positive_int(name: str, value: object) -> int:
    number = _check_int(name, value)
    if number < 1:
        raise ValueError(f"{name} must be at least 1, got {number}")
    return number


@dataclass(frozen=True)
class BucketSpec:
    """Limit definition: refill ``rate_per_second`` up to ``burst`` tokens."""

    rate_per_second: float
    burst: int

    def __post_init__(self) -> None:
        rate = _check_real("rate_per_second", self.rate_per_second)
        if rate <= 0:
            raise ValueError(f"rate_per_second must be positive, got {rate}")
        object.__setattr__(self, "rate_per_second", rate)
        object.__setattr__(self, "burst", _check_positive_int("burst", self.burst))


@dataclass(frozen=True)
class BucketState:
    """Tokens currently in a bucket and the time they were computed at."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        tokens = _check_real("tokens", self.tokens)
        if tokens < 0:
            raise ValueError(f"tokens must not be negative, got {tokens}")
        object.__setattr__(self, "tokens", tokens)
        object.__setattr__(self, "updated_at", _check_real("updated_at", self.updated_at))


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :func:`try_acquire`.

    ``allowed`` tells whether tokens were consumed; ``state`` is the state to
    store next (refilled to ``now`` in both cases); ``retry_after`` is 0.0 when
    allowed, otherwise the seconds to wait before ``cost`` tokens exist.
    """

    allowed: bool
    state: BucketState
    retry_after: float


def _check_cost(cost: object, spec: BucketSpec) -> int:
    value = _check_positive_int("cost", cost)
    if value > spec.burst:
        raise ValueError(f"cost {value} exceeds burst {spec.burst}; it can never be granted")
    return value


def refill(state: BucketState, spec: BucketSpec, now: object) -> BucketState:
    """Return ``state`` refilled to time ``now``, capped at ``spec.burst``.

    ``now`` must not be earlier than ``state.updated_at``.
    """
    _check_type(state, BucketState, "state")
    _check_type(spec, BucketSpec, "spec")
    current = _check_real("now", now)
    elapsed = current - state.updated_at
    if elapsed < 0:
        raise ValueError(f"now ({current}) is earlier than the last update ({state.updated_at})")
    tokens = min(float(spec.burst), state.tokens + elapsed * spec.rate_per_second)
    return BucketState(tokens=tokens, updated_at=current)


def wait_time(state: BucketState, spec: BucketSpec, now: object, cost: object = 1) -> float:
    """Seconds after ``now`` until ``cost`` tokens are available (0.0 if already)."""
    _check_type(state, BucketState, "state")
    _check_type(spec, BucketSpec, "spec")
    needed = _check_cost(cost, spec)
    refilled = refill(state, spec, now)
    missing = needed - refilled.tokens
    if missing <= 0:
        return 0.0
    return missing / spec.rate_per_second


def try_acquire(state: BucketState, spec: BucketSpec, now: object, cost: object = 1) -> AcquireResult:
    """Refill to ``now`` and consume ``cost`` tokens if enough are available."""
    _check_type(state, BucketState, "state")
    _check_type(spec, BucketSpec, "spec")
    needed = _check_cost(cost, spec)
    refilled = refill(state, spec, now)
    if refilled.tokens >= needed:
        remaining = BucketState(tokens=refilled.tokens - needed, updated_at=refilled.updated_at)
        return AcquireResult(allowed=True, state=remaining, retry_after=0.0)
    retry = (needed - refilled.tokens) / spec.rate_per_second
    return AcquireResult(allowed=False, state=refilled, retry_after=retry)


def _check_type(value: object, expected: type, name: str) -> None:
    if not isinstance(value, expected):
        raise TypeError(f"{name} must be a {expected.__name__}, got {type(value).__name__}")


@dataclass
class MultiKeyTokenBucket:
    """Independent token buckets keyed by non-empty strings.

    ``specs`` maps each known key to its :class:`BucketSpec`.  Every key starts
    full (``burst`` tokens) at its first use.  Using an unknown key raises
    :class:`KeyError`.
    """

    specs: Mapping[str, BucketSpec]
    _states: dict[str, BucketState] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        _check_type(self.specs, Mapping, "specs")
        if not self.specs:
            raise ValueError("specs must contain at least one key")
        checked: dict[str, BucketSpec] = {}
        for key, spec in self.specs.items():
            _check_key(key)
            _check_type(spec, BucketSpec, f"specs[{key!r}]")
            checked[key] = spec
        self.specs = dict(sorted(checked.items()))

    def keys(self) -> list[str]:
        """Known keys in sorted order."""
        return list(self.specs)

    def _spec(self, key: object) -> BucketSpec:
        _check_key(key)
        if key not in self.specs:
            raise KeyError(key)
        return self.specs[key]

    def _state(self, key: str, now: float) -> BucketState:
        if key not in self._states:
            spec = self.specs[key]
            return BucketState(tokens=float(spec.burst), updated_at=now)
        return self._states[key]

    def acquire(self, key: str, now: object, cost: object = 1) -> AcquireResult:
        """Try to take ``cost`` tokens from ``key`` at time ``now``."""
        spec = self._spec(key)
        current = _check_real("now", now)
        result = try_acquire(self._state(key, current), spec, current, cost)
        self._states[key] = result.state
        return result

    def available(self, key: str, now: object) -> float:
        """Tokens available for ``key`` at time ``now`` (state is not changed)."""
        spec = self._spec(key)
        current = _check_real("now", now)
        return refill(self._state(key, current), spec, current).tokens

    def wait_time(self, key: str, now: object, cost: object = 1) -> float:
        """Seconds until ``cost`` tokens are available for ``key`` (state is not changed)."""
        spec = self._spec(key)
        current = _check_real("now", now)
        return wait_time(self._state(key, current), spec, current, cost)


def _check_key(key: object) -> None:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must not be empty")
