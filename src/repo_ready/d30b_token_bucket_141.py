"""Deterministic multi-key token bucket rate limiter (variant d30b-141).

Each key owns an independent bucket that holds at most ``capacity`` tokens
(the burst ceiling) and gains ``refill_per_second`` tokens for every second of
elapsed time.  Time is never read from a clock: callers pass ``now`` in
seconds, so the same sequence of calls always yields the same results.

Public API:

* :class:`BucketConfig` - validated ``capacity`` / ``refill_per_second`` pair.
* :class:`MultiKeyTokenBucket` - per-key buckets with optional per-key configs.
* :class:`AcquireResult` / :class:`BucketSnapshot` - immutable results.
* :func:`refill_tokens` and :func:`estimate_wait_s` - pure refill arithmetic.

Errors: a value of the wrong type raises ``TypeError``; a value of the right
type that is out of range (or a time that runs backwards for a key) raises
``ValueError``.  Messages never echo input values.

Batches (:meth:`MultiKeyTokenBucket.consume_batch`) are validated completely
before any state changes, so a malformed record leaves the limiter untouched.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "AcquireResult",
    "BucketConfig",
    "BucketSnapshot",
    "MultiKeyTokenBucket",
    "estimate_wait_s",
    "refill_tokens",
]

BATCH_RECORD_FIELDS = frozenset({"key", "cost", "now"})


def _check_real(value: object, name: str) -> float:
    """Return ``value`` as a finite float; reject bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError("key must be a str")
    if not key:
        raise ValueError("key must be non-empty")
    return key


def _check_positive_cost(cost: object, capacity: int) -> float:
    value = _check_real(cost, "cost")
    if value <= 0:
        raise ValueError("cost must be positive")
    if value > capacity:
        raise ValueError("cost exceeds bucket capacity and can never be granted")
    return value


def _check_now(now: object) -> float:
    return _check_real(now, "now")


def refill_tokens(
    tokens: float,
    elapsed_s: float,
    refill_per_second: float,
    capacity: int,
) -> float:
    """Return the token level after ``elapsed_s`` seconds of refill, capped at ``capacity``."""
    current = _check_real(tokens, "tokens")
    elapsed = _check_real(elapsed_s, "elapsed_s")
    rate = _check_real(refill_per_second, "refill_per_second")
    if isinstance(capacity, bool) or not isinstance(capacity, int):
        raise TypeError("capacity must be an int")
    if capacity < 1:
        raise ValueError("capacity must be at least 1")
    if elapsed < 0:
        raise ValueError("elapsed_s must not be negative")
    if rate <= 0:
        raise ValueError("refill_per_second must be positive")
    return min(float(capacity), current + elapsed * rate)


def estimate_wait_s(tokens: float, cost: float, refill_per_second: float) -> float:
    """Return seconds until ``cost`` tokens are available; ``0.0`` if already available."""
    current = _check_real(tokens, "tokens")
    needed = _check_real(cost, "cost")
    rate = _check_real(refill_per_second, "refill_per_second")
    if needed <= 0:
        raise ValueError("cost must be positive")
    if rate <= 0:
        raise ValueError("refill_per_second must be positive")
    deficit = needed - current
    if deficit <= 0:
        return 0.0
    return deficit / rate


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity``, whole tokens) and refill rate (tokens/second)."""

    capacity: int
    refill_per_second: float

    def __post_init__(self) -> None:
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, int):
            raise TypeError("capacity must be an int")
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1")
        rate = _check_real(self.refill_per_second, "refill_per_second")
        if rate <= 0:
            raise ValueError("refill_per_second must be positive")
        object.__setattr__(self, "refill_per_second", rate)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one token request."""

    key: str
    allowed: bool
    remaining_tokens: float
    retry_after_s: float


@dataclass(frozen=True)
class BucketSnapshot:
    """Stored state of one bucket as of its last update."""

    key: str
    tokens: float
    updated_at: float
    capacity: int
    refill_per_second: float


@dataclass
class _BucketState:
    tokens: float
    updated_at: float


@dataclass
class MultiKeyTokenBucket:
    """Independent token buckets keyed by string, with an optional per-key config."""

    default: BucketConfig
    per_key: Mapping[str, BucketConfig] = field(default_factory=dict)
    _states: dict[str, _BucketState] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        if not isinstance(self.per_key, Mapping):
            raise TypeError("per_key must be a mapping of key to BucketConfig")
        checked: dict[str, BucketConfig] = {}
        for key, config in self.per_key.items():
            checked_key = _check_key(key)
            if not isinstance(config, BucketConfig):
                raise TypeError("per_key values must be BucketConfig instances")
            checked[checked_key] = config
        self.per_key = checked

    def config_for(self, key: str) -> BucketConfig:
        """Return the config that applies to ``key``."""
        return self.per_key.get(_check_key(key), self.default)

    def _state_at(self, key: str, now: float) -> tuple[BucketConfig, float, float]:
        """Return (config, tokens refilled to ``now``, previous update time) without mutating."""
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return config, float(config.capacity), now
        if now < state.updated_at:
            raise ValueError("now must not be earlier than the key's last update")
        tokens = refill_tokens(
            state.tokens, now - state.updated_at, config.refill_per_second, config.capacity
        )
        return config, tokens, state.updated_at

    def _acquire(self, key: str, cost: object, now: object) -> AcquireResult:
        checked_key = _check_key(key)
        checked_now = _check_now(now)
        config = self.config_for(checked_key)
        checked_cost = _check_positive_cost(cost, config.capacity)
        _, tokens, _ = self._state_at(checked_key, checked_now)
        if tokens >= checked_cost:
            remaining = tokens - checked_cost
            allowed = True
            retry_after = 0.0
        else:
            remaining = tokens
            allowed = False
            retry_after = estimate_wait_s(tokens, checked_cost, config.refill_per_second)
        self._states[checked_key] = _BucketState(tokens=remaining, updated_at=checked_now)
        return AcquireResult(
            key=checked_key,
            allowed=allowed,
            remaining_tokens=remaining,
            retry_after_s=retry_after,
        )

    def acquire(self, key: str, cost: float | int = 1, *, now: float | int) -> AcquireResult:
        """Try to take ``cost`` tokens from ``key`` at time ``now``.

        Tokens are refilled up to ``now`` either way; they are only deducted
        when the request is allowed.  A denied request reports how long to
        wait before it would succeed.
        """
        return self._acquire(key, cost, now)

    def wait_time(self, key: str, cost: float | int = 1, *, now: float | int) -> float:
        """Seconds from ``now`` until ``cost`` tokens would be granted; does not mutate state."""
        checked_key = _check_key(key)
        checked_now = _check_now(now)
        config = self.config_for(checked_key)
        checked_cost = _check_positive_cost(cost, config.capacity)
        _, tokens, _ = self._state_at(checked_key, checked_now)
        return estimate_wait_s(tokens, checked_cost, config.refill_per_second)

    def consume_batch(self, requests: Sequence[Mapping[str, Any]]) -> tuple[AcquireResult, ...]:
        """Apply several requests in the given order; results follow the same order.

        Each record is a mapping with exactly the fields ``key``, ``cost`` and
        ``now``.  All records are validated before any state changes; if a
        later record fails (for example a time that runs backwards), the
        limiter is left exactly as it was.
        """
        if not isinstance(requests, (list, tuple)):
            raise TypeError("requests must be a list or tuple of records")
        for record in requests:
            if not isinstance(record, Mapping):
                raise TypeError("each request must be a mapping")
            if set(record.keys()) != BATCH_RECORD_FIELDS:
                raise ValueError("each request must have exactly the fields key, cost, now")
        saved = dict(self._states)
        results: list[AcquireResult] = []
        try:
            for record in requests:
                results.append(self._acquire(record["key"], record["cost"], record["now"]))
        except Exception:
            self._states = saved
            raise
        return tuple(results)

    def snapshot(self) -> tuple[BucketSnapshot, ...]:
        """Stored state of every known key, sorted by key."""
        out = []
        for key in sorted(self._states):
            state = self._states[key]
            config = self.config_for(key)
            out.append(
                BucketSnapshot(
                    key=key,
                    tokens=state.tokens,
                    updated_at=state.updated_at,
                    capacity=config.capacity,
                    refill_per_second=config.refill_per_second,
                )
            )
        return tuple(out)
