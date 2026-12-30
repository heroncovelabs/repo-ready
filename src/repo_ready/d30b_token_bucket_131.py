"""Deterministic multi-key token bucket rate limiter (variant d30b-131).

Each key owns a bucket that holds at most ``capacity`` tokens (the burst
ceiling) and refills continuously at ``refill_rate`` tokens per second.
Time is always injected by the caller, so results never depend on a clock.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "BucketConfig",
    "BucketState",
    "Decision",
    "TokenBucketLimiter",
    "refill",
    "simulate",
    "wait_seconds",
]


def _require_number(value: object, field: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if number < 0 or (number == 0 and not allow_zero):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field} must be {bound}, got {value!r}")
    return number


def _require_key(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"key must be a non-empty string, got {value!r}")
    return value.strip()


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity``) and refill speed in tokens per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _require_number(self.capacity, "capacity", allow_zero=False))
        object.__setattr__(
            self, "refill_rate", _require_number(self.refill_rate, "refill_rate", allow_zero=False)
        )


@dataclass(frozen=True)
class BucketState:
    """Token count of one bucket as of ``updated_at`` (seconds)."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _require_number(self.tokens, "tokens", allow_zero=True))
        object.__setattr__(
            self, "updated_at", _require_number(self.updated_at, "updated_at", allow_zero=True)
        )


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
    now = _require_number(now, "now", allow_zero=True)
    if state.tokens > config.capacity:
        raise ValueError(f"tokens ({state.tokens}) exceed capacity ({config.capacity})")
    if now < state.updated_at:
        raise ValueError(f"now ({now}) is earlier than last update ({state.updated_at})")
    tokens = min(config.capacity, state.tokens + (now - state.updated_at) * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_seconds(tokens: float, cost: float, config: BucketConfig) -> float:
    """Seconds until a bucket holding ``tokens`` can pay ``cost``; 0.0 if it already can."""
    tokens = _require_number(tokens, "tokens", allow_zero=True)
    cost = _require_cost(cost, config)
    if tokens > config.capacity:
        raise ValueError(f"tokens ({tokens}) exceed capacity ({config.capacity})")
    if tokens >= cost:
        return 0.0
    return (cost - tokens) / config.refill_rate


def _require_cost(cost: object, config: BucketConfig) -> float:
    number = _require_number(cost, "cost", allow_zero=False)
    if number > config.capacity:
        raise ValueError(f"cost ({number}) exceeds capacity ({config.capacity}) and can never succeed")
    return number


class TokenBucketLimiter:
    """Token buckets keyed by string; unseen keys start full at their first use."""

    def __init__(
        self,
        default: BucketConfig,
        *,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise ValueError(f"default must be a BucketConfig, got {default!r}")
        self._default = default
        self._overrides: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            normalized = _require_key(key)
            if not isinstance(config, BucketConfig):
                raise ValueError(f"override for {normalized!r} must be a BucketConfig, got {config!r}")
            if normalized in self._overrides:
                raise ValueError(f"duplicate override key {normalized!r}")
            self._overrides[normalized] = config
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        return self._overrides.get(_require_key(key), self._default)

    def peek(self, key: str, now: float) -> BucketState:
        """Return the bucket as of ``now`` without consuming or storing anything."""
        key = _require_key(key)
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=_require_number(now, "now", allow_zero=True))
        return refill(state, config, now)

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available for ``key``."""
        return wait_seconds(self.peek(key, now).tokens, cost, self.config_for(key))

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Consume ``cost`` tokens if available; a denied attempt consumes nothing."""
        key = _require_key(key)
        config = self.config_for(key)
        cost = _require_cost(cost, config)
        state = self.peek(key, now)
        allowed = state.tokens >= cost
        if allowed:
            state = replace(state, tokens=state.tokens - cost)
        self._states[key] = state
        return Decision(
            key=key,
            at=state.updated_at,
            cost=cost,
            allowed=allowed,
            tokens_remaining=state.tokens,
            wait_seconds=0.0 if allowed else wait_seconds(state.tokens, cost, config),
        )

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """All tracked buckets, sorted by key."""
        return tuple(sorted(self._states.items()))


def _parse_request(record: object, index: int) -> tuple[float, str, float]:
    if not isinstance(record, Mapping):
        raise ValueError(f"request #{index} must be a mapping, got {record!r}")
    unknown = set(record) - {"key", "at", "cost"}
    if unknown:
        raise ValueError(f"request #{index} has unknown fields {sorted(map(str, unknown))}")
    if "key" not in record or "at" not in record:
        raise ValueError(f"request #{index} requires 'key' and 'at'")
    key = _require_key(record["key"])
    at = _require_number(record["at"], f"request #{index} at", allow_zero=True)
    cost = _require_number(record.get("cost", 1), f"request #{index} cost", allow_zero=False)
    return at, key, cost


def simulate(
    requests: Iterable[Mapping[str, Any]],
    default: BucketConfig,
    *,
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Replay ``requests`` (``{"key", "at", "cost"?}``) on a fresh limiter.

    Requests are processed by time, then key, then input position, so the
    result does not depend on how simultaneous requests were listed. Every
    record is validated before any is applied.
    """
    parsed = [(*_parse_request(record, index), index) for index, record in enumerate(requests)]
    limiter = TokenBucketLimiter(default, overrides=overrides)
    for at, key, cost, index in parsed:
        if cost > limiter.config_for(key).capacity:
            raise ValueError(f"request #{index} cost ({cost}) exceeds capacity for {key!r}")
    parsed.sort(key=lambda item: (item[0], item[1], item[3]))
    return [limiter.try_acquire(key, at, cost) for at, key, cost, _ in parsed]
