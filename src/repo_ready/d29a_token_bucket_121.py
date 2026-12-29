"""Deterministic multi-key token bucket rate limiter (variant d29a-121).

Each key owns an independent bucket described by a :class:`BucketConfig`:
``burst`` is the bucket capacity (the burst ceiling; a bucket starts full) and
``rate_per_second`` is the refill speed.  Tokens refill continuously as
``tokens = min(burst, tokens + elapsed * rate_per_second)``.

Time is never read from a clock: every call takes an explicit ``now`` in
seconds, so identical call sequences always produce identical results.  Time
may not move backwards for a given key.

Only the standard library is used.
"""

from __future__ import annotations

import math
import types
from dataclasses import dataclass
from typing import Dict, Mapping, Tuple, Union

__all__ = [
    "AcquireResult",
    "BucketConfig",
    "BucketState",
    "TokenBucketLimiter",
    "refill",
    "wait_time_seconds",
]

Number = Union[int, float]


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


def _check_real(value: object, name: str) -> float:
    """Return ``value`` as a finite float; reject bool, non-numbers, inf/nan."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent as a float") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _check_burst(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"burst must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError("burst must be at least 1")
    return value


def _check_cost(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"cost must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError("cost must be at least 1")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Static limits of one bucket.

    ``rate_per_second`` must be a finite number greater than zero and ``burst``
    an int of at least 1.  Both are validated on construction.
    """

    rate_per_second: float
    burst: int

    def __post_init__(self) -> None:
        rate = _check_real(self.rate_per_second, "rate_per_second")
        if rate <= 0:
            raise ValueError("rate_per_second must be greater than 0")
        object.__setattr__(self, "rate_per_second", rate)
        object.__setattr__(self, "burst", _check_burst(self.burst))


@dataclass(frozen=True)
class BucketState:
    """Token count of a bucket as of time ``updated_at`` (seconds)."""

    tokens: float
    updated_at: float


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`TokenBucketLimiter.acquire`.

    ``retry_after`` is ``0.0`` when allowed, otherwise the seconds until enough
    tokens would be available for the requested cost.
    """

    allowed: bool
    remaining: float
    retry_after: float


def refill(state: BucketState, config: BucketConfig, now: object) -> BucketState:
    """Return the bucket state advanced to ``now``, capped at the burst ceiling."""
    if not isinstance(config, BucketConfig):
        raise TypeError("config must be a BucketConfig")
    if not isinstance(state, BucketState):
        raise TypeError("state must be a BucketState")
    current = _check_real(now, "now")
    if current < state.updated_at:
        raise ValueError("now must not be earlier than the last update")
    elapsed = current - state.updated_at
    tokens = min(float(config.burst), state.tokens + elapsed * config.rate_per_second)
    return BucketState(tokens=tokens, updated_at=current)


def wait_time_seconds(tokens: object, config: BucketConfig, cost: object) -> float:
    """Seconds until ``cost`` tokens are available, given ``tokens`` right now.

    Raises ``ValueError`` when ``cost`` exceeds the burst ceiling, because such
    a request can never be satisfied.
    """
    if not isinstance(config, BucketConfig):
        raise TypeError("config must be a BucketConfig")
    available = _check_real(tokens, "tokens")
    needed = _check_cost(cost)
    if needed > config.burst:
        raise ValueError(f"cost {needed} exceeds burst ceiling {config.burst}")
    if available >= needed:
        return 0.0
    return (needed - available) / config.rate_per_second


class TokenBucketLimiter:
    """Independent token buckets keyed by string, sharing a default config.

    Keys without an explicit :meth:`configure` call use ``default_config``.
    """

    def __init__(self, default_config: BucketConfig, start: object = 0) -> None:
        if not isinstance(default_config, BucketConfig):
            raise TypeError("default_config must be a BucketConfig")
        self._default = default_config
        self._start = _check_real(start, "start")
        self._configs: Dict[str, BucketConfig] = {}
        self._states: Dict[str, BucketState] = {}

    @property
    def default_config(self) -> BucketConfig:
        return self._default

    def configure(self, key: str, config: BucketConfig) -> None:
        """Set a per-key config. Changing config resets that key's bucket to full."""
        name = _check_key(key)
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        self._configs[name] = config
        self._states.pop(name, None)

    def config_for(self, key: str) -> BucketConfig:
        name = _check_key(key)
        return self._configs.get(name, self._default)

    def keys(self) -> Tuple[str, ...]:
        """Keys with a configured config or existing state, in sorted order."""
        return tuple(sorted(set(self._configs) | set(self._states)))

    def _state_at(self, name: str, now: object) -> Tuple[BucketState, BucketConfig]:
        config = self._configs.get(name, self._default)
        state = self._states.get(name)
        if state is None:
            state = BucketState(tokens=float(config.burst), updated_at=self._start)
        return refill(state, config, now), config

    def tokens_available(self, key: str, now: object) -> float:
        """Tokens available for ``key`` at ``now`` without consuming any."""
        name = _check_key(key)
        state, _ = self._state_at(name, now)
        return state.tokens

    def wait_time(self, key: str, cost: object, now: object) -> float:
        """Seconds from ``now`` until ``cost`` tokens could be taken from ``key``."""
        name = _check_key(key)
        needed = _check_cost(cost)
        state, config = self._state_at(name, now)
        return wait_time_seconds(state.tokens, config, needed)

    def acquire(self, key: str, cost: object, now: object) -> AcquireResult:
        """Try to take ``cost`` tokens from ``key`` at ``now``."""
        name = _check_key(key)
        needed = _check_cost(cost)
        state, config = self._state_at(name, now)
        if needed > config.burst:
            raise ValueError(f"cost {needed} exceeds burst ceiling {config.burst}")
        if state.tokens >= needed:
            remaining = state.tokens - needed
            self._states[name] = BucketState(tokens=remaining, updated_at=state.updated_at)
            return AcquireResult(allowed=True, remaining=remaining, retry_after=0.0)
        self._states[name] = state
        wait = wait_time_seconds(state.tokens, config, needed)
        return AcquireResult(allowed=False, remaining=state.tokens, retry_after=wait)

    def snapshot(self) -> Mapping[str, BucketState]:
        """Copy of the stored states, keyed in sorted order."""
        copied = {name: self._states[name] for name in sorted(self._states)}
        return types.MappingProxyType(copied)
