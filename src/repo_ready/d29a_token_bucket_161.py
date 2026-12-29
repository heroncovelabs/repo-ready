"""Deterministic multi-key token bucket rate limiter (variant d29a-161).

Each key owns an independent bucket that holds at most ``capacity`` tokens (the
burst ceiling) and refills continuously at ``rate_per_second`` tokens per
second.  Time is supplied by the caller as integer milliseconds, so the module
never reads a clock and identical call sequences always produce identical
results.  Refill arithmetic uses :class:`fractions.Fraction`, so there is no
floating-point drift.

Public API:

* :class:`BucketConfig` - validated rate and burst capacity.
* :class:`BucketState` - tokens held by one bucket and the time it was updated.
* :class:`AcquireResult` - outcome of a single acquire attempt.
* :func:`refill` - pure refill step for one bucket.
* :func:`wait_time_ms` - pure estimate of the wait until ``cost`` tokens exist.
* :class:`TokenBucketLimiter` - per-key limiter with optional per-key configs.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from collections.abc import Mapping
from typing import Union

__all__ = [
    "AcquireResult",
    "BucketConfig",
    "BucketState",
    "MS_PER_SECOND",
    "TokenBucketLimiter",
    "refill",
    "wait_time_ms",
]

MS_PER_SECOND = 1000

Number = Union[int, float]


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_rate(value: object) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"rate_per_second must be an int or float, got {type(value).__name__}"
        )
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("rate_per_second must be finite")
    if value <= 0:
        raise ValueError(f"rate_per_second must be > 0, got {value}")
    # Fraction(float) is exact and Fraction(int) accepts arbitrarily large ints.
    return Fraction(value)


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty str")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Refill rate and burst ceiling for one bucket.

    ``rate_per_second`` is an int or float > 0 and finite.
    ``capacity`` is the maximum number of tokens (the burst ceiling), an int >= 1.
    """

    rate_per_second: Number
    capacity: int

    def __post_init__(self) -> None:
        rate = _check_rate(self.rate_per_second)
        capacity = _check_int(self.capacity, "capacity", 1)
        # Normalise to exact types so equal configs compare and hash equal.
        object.__setattr__(self, "rate_per_second", rate)
        object.__setattr__(self, "capacity", capacity)


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket (exact fraction) and the ms time it was updated."""

    tokens: Fraction
    updated_at_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.tokens, Fraction):
            raise TypeError(
                f"tokens must be a Fraction, got {type(self.tokens).__name__}"
            )
        if self.tokens < 0:
            raise ValueError("tokens must be >= 0")
        _check_int(self.updated_at_ms, "updated_at_ms", 0)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``remaining`` is the whole number of tokens left after the attempt.
    ``retry_after_ms`` is 0 when allowed, otherwise the ms to wait before
    ``cost`` tokens are available.
    """

    key: str
    allowed: bool
    cost: int
    remaining: int
    retry_after_ms: int


def refill(state: BucketState, config: BucketConfig, now_ms: int) -> BucketState:
    """Return ``state`` advanced to ``now_ms``, capped at ``config.capacity``.

    Raises ValueError if ``now_ms`` is earlier than the state's update time.
    """
    _check_config(config)
    _check_state(state)
    now = _check_int(now_ms, "now_ms", 0)
    if now < state.updated_at_ms:
        raise ValueError(
            f"now_ms {now} is before last update {state.updated_at_ms}"
        )
    elapsed = now - state.updated_at_ms
    tokens = state.tokens + Fraction(elapsed) * config.rate_per_second / MS_PER_SECOND
    if tokens > config.capacity:
        tokens = Fraction(config.capacity)
    return BucketState(tokens=tokens, updated_at_ms=now)


def wait_time_ms(tokens: Fraction, config: BucketConfig, cost: int = 1) -> int:
    """Milliseconds (rounded up) until ``cost`` tokens are available.

    ``tokens`` is the bucket content at the moment of the estimate.  Returns 0
    when enough tokens are already present.  Raises ValueError if ``cost``
    exceeds the burst capacity, since such a request can never succeed.
    """
    _check_config(config)
    _check_cost(cost, config)
    if not isinstance(tokens, Fraction):
        raise TypeError(f"tokens must be a Fraction, got {type(tokens).__name__}")
    if tokens < 0:
        raise ValueError("tokens must be >= 0")
    missing = Fraction(cost) - tokens
    if missing <= 0:
        return 0
    ms = missing * MS_PER_SECOND / config.rate_per_second
    whole = ms.numerator // ms.denominator
    return whole if whole == ms else whole + 1


def _check_config(config: object) -> None:
    if not isinstance(config, BucketConfig):
        raise TypeError(f"config must be a BucketConfig, got {type(config).__name__}")


def _check_state(state: object) -> None:
    if not isinstance(state, BucketState):
        raise TypeError(f"state must be a BucketState, got {type(state).__name__}")


def _check_cost(cost: object, config: BucketConfig) -> int:
    value = _check_int(cost, "cost", 1)
    if value > config.capacity:
        raise ValueError(
            f"cost {value} exceeds burst capacity {config.capacity}"
        )
    return value


class TokenBucketLimiter:
    """Independent token buckets keyed by string, with deterministic ordering.

    ``default`` applies to every key without an entry in ``overrides``.
    Each key's bucket starts full at the first time the key is seen.
    """

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        _check_config(default)
        overrides = {} if overrides is None else overrides
        if not isinstance(overrides, Mapping):
            raise TypeError(
                f"overrides must be a Mapping, got {type(overrides).__name__}"
            )
        checked: dict[str, BucketConfig] = {}
        for key in overrides:
            _check_key(key)
        for key in sorted(overrides):
            _check_config(overrides[key])
            checked[key] = overrides[key]
        self._default = default
        self._configs = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the config that applies to ``key``."""
        return self._configs.get(_check_key(key), self._default)

    def _state_at(self, key: str, now_ms: int) -> BucketState:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            _check_int(now_ms, "now_ms", 0)
            return BucketState(tokens=Fraction(config.capacity), updated_at_ms=now_ms)
        return refill(state, config, now_ms)

    def try_acquire(self, key: str, now_ms: int, cost: int = 1) -> AcquireResult:
        """Take ``cost`` tokens for ``key`` if available; never blocks.

        A denied attempt does not consume tokens but still advances the refill
        clock for that key.
        """
        key = _check_key(key)
        config = self.config_for(key)
        units = _check_cost(cost, config)
        state = self._state_at(key, now_ms)
        if state.tokens >= units:
            state = BucketState(
                tokens=state.tokens - units, updated_at_ms=state.updated_at_ms
            )
            allowed, retry = True, 0
        else:
            allowed, retry = False, wait_time_ms(state.tokens, config, units)
        self._states[key] = state
        return AcquireResult(
            key=key,
            allowed=allowed,
            cost=units,
            remaining=state.tokens.numerator // state.tokens.denominator,
            retry_after_ms=retry,
        )

    def wait_time_ms(self, key: str, now_ms: int, cost: int = 1) -> int:
        """Estimate ms until ``cost`` tokens for ``key`` are available.

        Does not change the limiter state.
        """
        key = _check_key(key)
        config = self.config_for(key)
        units = _check_cost(cost, config)
        state = self._state_at(key, now_ms)
        return wait_time_ms(state.tokens, config, units)

    def available(self, key: str, now_ms: int) -> int:
        """Whole tokens available for ``key`` at ``now_ms``; no state change."""
        key = _check_key(key)
        state = self._state_at(key, now_ms)
        return state.tokens.numerator // state.tokens.denominator

    def keys(self) -> tuple[str, ...]:
        """Keys with tracked buckets, sorted."""
        return tuple(sorted(self._states))

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """(key, state) pairs for all tracked buckets, sorted by key."""
        return tuple((k, self._states[k]) for k in self.keys())


