"""Deterministic multi-key token bucket rate limiter (variant d30a-241).

Each key owns a bucket that holds at most ``capacity`` tokens (the burst
ceiling) and regains ``refill_rate`` tokens per second.  Time is never read
from a clock: every call takes an explicit ``now`` timestamp in seconds, so
identical call sequences always produce identical decisions.  Buckets start
full the first time a key is seen, and timestamps for a key may never move
backwards.

``TokenBucketLimiter.snapshot`` exports bucket state as plain records sorted
by key and ``TokenBucketLimiter.restore`` loads them back, rejecting any
malformed record.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

RECORD_FIELDS = frozenset({"key", "tokens", "updated_at"})


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and refill speed (tokens/second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        _require_positive("capacity", self.capacity)
        _require_positive("refill_rate", self.refill_rate)


@dataclass(frozen=True)
class BucketState:
    """Token count of one bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        _require_non_negative("tokens", self.tokens)
        _require_non_negative("updated_at", self.updated_at)


@dataclass(frozen=True)
class Decision:
    """Outcome of an acquire attempt for ``key`` at a given time."""

    key: str
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    _require_non_negative("now", now)
    if now < state.updated_at:
        raise ValueError(
            f"now ({now}) is earlier than the last update ({state.updated_at})"
        )
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(tokens: float, cost: float, config: BucketConfig) -> float:
    """Seconds until a bucket holding ``tokens`` can pay ``cost``."""
    _require_non_negative("tokens", tokens)
    _validate_cost(cost, config)
    if tokens > config.capacity:
        raise ValueError(
            f"tokens ({tokens}) exceed the burst ceiling ({config.capacity})"
        )
    deficit = cost - tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Token buckets keyed by name, sharing a default config.

    ``overrides`` assigns a different ``BucketConfig`` to specific keys.
    """

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, Mapping):
            raise TypeError("overrides must be a mapping of key -> BucketConfig")
        for key, config in overrides.items():
            _validate_key(key)
            if not isinstance(config, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig")
        self._default = default
        self._overrides = dict(overrides)
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the config that applies to ``key``."""
        _validate_key(key)
        return self._overrides.get(key, self._default)

    def peek(self, key: str, now: float) -> float:
        """Return the tokens ``key`` would hold at ``now`` without consuming."""
        return self._current(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds from ``now`` until ``key`` can pay ``cost``."""
        state = self._current(key, now)
        return wait_time(state.tokens, cost, self.config_for(key))

    def acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Take ``cost`` tokens from ``key`` if available.

        A denied attempt consumes nothing but still records the refill, so
        later calls cannot use an earlier timestamp.
        """
        config = self.config_for(key)
        _validate_cost(cost, config)
        state = self._current(key, now)
        if state.tokens >= cost:
            state = BucketState(tokens=state.tokens - cost, updated_at=now)
            allowed = True
        else:
            allowed = False
        self._states[key] = state
        return Decision(
            key=key,
            allowed=allowed,
            tokens_remaining=state.tokens,
            wait_seconds=0.0 if allowed else wait_time(state.tokens, cost, config),
        )

    def keys(self) -> list[str]:
        """Return the keys with recorded state, sorted."""
        return sorted(self._states)

    def snapshot(self) -> list[dict[str, float | str]]:
        """Export recorded bucket state as records sorted by key."""
        return [
            {
                "key": key,
                "tokens": self._states[key].tokens,
                "updated_at": self._states[key].updated_at,
            }
            for key in self.keys()
        ]

    def restore(self, records: Iterable[Mapping[str, object]]) -> None:
        """Replace all bucket state with ``records`` from ``snapshot``.

        Every record is validated before any state changes, so a malformed
        record leaves the limiter untouched.
        """
        if isinstance(records, (str, bytes, Mapping)):
            raise TypeError("records must be an iterable of mappings")
        states: dict[str, BucketState] = {}
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise TypeError(f"record {index} must be a mapping")
            fields = set(record)
            if fields != RECORD_FIELDS:
                missing = sorted(RECORD_FIELDS - fields, key=str)
                extra = sorted(fields - RECORD_FIELDS, key=str)
                raise ValueError(
                    f"record {index} has missing fields {missing} "
                    f"and unexpected fields {extra}"
                )
            key = record["key"]
            _validate_key(key)
            if key in states:
                raise ValueError(f"record {index} duplicates key {key!r}")
            state = BucketState(tokens=record["tokens"], updated_at=record["updated_at"])
            capacity = self.config_for(key).capacity
            if state.tokens > capacity:
                raise ValueError(
                    f"record {index} tokens ({state.tokens}) exceed the "
                    f"burst ceiling ({capacity})"
                )
            states[key] = state
        self._states = states

    def _current(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        _require_non_negative("now", now)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=now)
        return refill(state, config, now)


def _validate_key(key: object) -> None:
    if not isinstance(key, str):
        raise TypeError(f"key must be a string, got {type(key).__name__}")
    if not key or key.strip() != key:
        raise ValueError(
            f"key must be non-empty without surrounding whitespace, got {key!r}"
        )


def _validate_cost(cost: float, config: BucketConfig) -> None:
    _require_positive("cost", cost)
    if cost > config.capacity:
        raise ValueError(
            f"cost ({cost}) exceeds the burst ceiling ({config.capacity})"
        )


def _require_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be finite, got {value}")


def _require_positive(name: str, value: object) -> None:
    _require_number(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _require_non_negative(name: str, value: object) -> None:
    _require_number(name, value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
