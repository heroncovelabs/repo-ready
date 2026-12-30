"""Deterministic multi-key token bucket rate limiter (variant d30b-191).

Each key owns a bucket that holds at most ``capacity`` tokens (the burst
ceiling) and refills continuously at ``refill_rate`` tokens per second. Time is
always injected by the caller, so results never depend on the wall clock. A
bucket starts full the first time its key is seen.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BucketConfig",
    "BucketState",
    "Decision",
    "TokenBucketLimiter",
    "refill",
    "simulate_requests",
    "wait_seconds",
]


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return result


def _positive(value: object, field: str) -> float:
    result = _number(value, field)
    if result <= 0:
        raise ValueError(f"{field} must be > 0, got {value!r}")
    return result


def _non_negative(value: object, field: str) -> float:
    result = _number(value, field)
    if result < 0:
        raise ValueError(f"{field} must be >= 0, got {value!r}")
    return result


def _key(value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"key must be a non-empty string without surrounding whitespace, got {value!r}")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and refill speed (tokens per second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive(self.capacity, "capacity"))
        object.__setattr__(self, "refill_rate", _positive(self.refill_rate, "refill_rate"))


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of time ``updated_at`` (seconds)."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _non_negative(self.tokens, "tokens"))
        object.__setattr__(self, "updated_at", _non_negative(self.updated_at, "updated_at"))


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt."""

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _non_negative(now, "now")
    if now < state.updated_at:
        raise ValueError(f"time went backwards: now={now!r} < updated_at={state.updated_at!r}")
    tokens = min(config.capacity, state.tokens + (now - state.updated_at) * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_seconds(tokens: float, cost: float, config: BucketConfig) -> float:
    """Seconds until a bucket holding ``tokens`` can afford ``cost``."""
    tokens = _non_negative(tokens, "tokens")
    cost = _validate_cost(cost, config)
    if tokens >= cost:
        return 0.0
    return (cost - tokens) / config.refill_rate


def _validate_cost(cost: object, config: BucketConfig) -> float:
    result = _positive(cost, "cost")
    if result > config.capacity:
        raise ValueError(f"cost {result!r} exceeds burst ceiling {config.capacity!r}")
    return result


class TokenBucketLimiter:
    """Token buckets keyed by string, with optional per-key configuration."""

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise ValueError("default must be a BucketConfig")
        checked: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise ValueError(f"override for {key!r} must be a BucketConfig")
            checked[_key(key)] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        return self._overrides.get(_key(key), self._default)

    def _state_at(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=_non_negative(now, "now"))
        return refill(state, config, now)

    def tokens(self, key: str, *, now: float) -> float:
        """Tokens available to ``key`` at ``now`` without consuming any."""
        return self._state_at(key, now).tokens

    def wait_time(self, key: str, cost: float = 1, *, now: float) -> float:
        """Seconds ``key`` must wait from ``now`` before ``cost`` would be allowed."""
        return wait_seconds(self._state_at(key, now).tokens, cost, self.config_for(key))

    def try_acquire(self, key: str, cost: float = 1, *, now: float) -> Decision:
        """Consume ``cost`` tokens if available; never blocks."""
        config = self.config_for(key)
        cost = _validate_cost(cost, config)
        state = self._state_at(key, now)
        wait = wait_seconds(state.tokens, cost, config)
        allowed = wait == 0.0
        if allowed:
            state = BucketState(tokens=state.tokens - cost, updated_at=state.updated_at)
        self._states[key] = state
        return Decision(
            key=key,
            at=state.updated_at,
            cost=cost,
            allowed=allowed,
            tokens_remaining=state.tokens,
            wait_seconds=wait,
        )

    def snapshot(self, *, now: float) -> list[tuple[str, float]]:
        """``(key, tokens)`` for every seen key at ``now``, sorted by key."""
        return [(key, self.tokens(key, now=now)) for key in sorted(self._states)]


def simulate_requests(
    requests: Iterable[Mapping[str, object]],
    default: BucketConfig,
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Replay request records ``{"key", "at", "cost"?}`` through a fresh limiter.

    Records are processed in ``(at, key)`` order; records that tie on both keep
    their input order. ``cost`` defaults to 1. Malformed records raise
    ``ValueError`` before any request is applied.
    """
    parsed: list[tuple[float, str, float]] = []
    for index, record in enumerate(requests):
        if not isinstance(record, Mapping):
            raise ValueError(f"request #{index} must be a mapping, got {record!r}")
        unknown = set(record) - {"key", "at", "cost"}
        if unknown:
            raise ValueError(f"request #{index} has unknown fields {sorted(map(str, unknown))}")
        if "key" not in record or "at" not in record:
            raise ValueError(f"request #{index} requires 'key' and 'at'")
        key = _key(record["key"])
        at = _non_negative(record["at"], "at")
        cost = _positive(record.get("cost", 1), "cost")
        parsed.append((at, key, cost))

    limiter = TokenBucketLimiter(default, overrides)
    for _, key, cost in parsed:
        _validate_cost(cost, limiter.config_for(key))
    parsed.sort(key=lambda item: (item[0], item[1]))
    return [limiter.try_acquire(key, cost, now=at) for at, key, cost in parsed]
