"""Deterministic multi-key token bucket rate limiter (variant d28f-221).

Each key owns a bucket that holds at most ``capacity`` tokens (the burst
ceiling) and refills continuously at ``refill_rate`` tokens per second.  A
request costing ``cost`` tokens is allowed when the bucket holds enough
tokens; otherwise it is denied and the decision reports how many seconds the
caller must wait before the same request would succeed.

The limiter never reads a clock: every operation takes an explicit ``now``
timestamp in seconds, so results are fully reproducible.  Timestamps for a
key must not move backwards.  Buckets start full the first time a key is
seen.  All numeric inputs must be finite real numbers (``bool`` is rejected).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# Tolerance absorbing float rounding in refill math, so a request made exactly
# at its estimated wait time is not denied by a 1e-16 shortfall.
_EPSILON = 1e-9


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity``) and refill speed in tokens per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        _require_positive("capacity", self.capacity)
        _require_positive("refill_rate", self.refill_rate)


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of timestamp ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        _require_finite("tokens", self.tokens)
        _require_finite("updated_at", self.updated_at)
        if self.tokens < 0:
            raise ValueError("tokens must be >= 0")


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt for ``key`` at timestamp ``at``."""

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    _require_finite("now", now)
    if now < state.updated_at:
        raise ValueError("now must not be earlier than the last update")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(state: BucketState, config: BucketConfig, cost: float = 1.0) -> float:
    """Seconds from ``state.updated_at`` until ``cost`` tokens are available."""
    _validate_cost(cost, config)
    deficit = cost - state.tokens
    if deficit <= _EPSILON:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Token buckets keyed by name, with optional per-key configurations."""

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        checked: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            _require_key(key)
            if not isinstance(config, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig")
            checked[key] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        _require_key(key)
        return self._overrides.get(key, self._default)

    def peek(self, key: str, now: float) -> BucketState:
        """Return the refilled state of ``key`` at ``now`` without mutating it."""
        config = self.config_for(key)
        _require_finite("now", now)
        state = self._states.get(key, BucketState(tokens=config.capacity, updated_at=now))
        return refill(state, config, now)

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Seconds after ``now`` until ``key`` can afford ``cost`` tokens."""
        return wait_time(self.peek(key, now), self.config_for(key), cost)

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> Decision:
        """Consume ``cost`` tokens from ``key`` if available and report the outcome."""
        config = self.config_for(key)
        state = self.peek(key, now)
        wait = wait_time(state, config, cost)
        allowed = wait == 0.0
        if allowed:
            state = BucketState(tokens=max(0.0, state.tokens - cost), updated_at=now)
        self._states[key] = state
        return Decision(
            key=key,
            at=now,
            cost=cost,
            allowed=allowed,
            tokens_remaining=state.tokens,
            wait_seconds=wait,
        )

    def snapshot(self, now: float) -> list[tuple[str, BucketState]]:
        """Return every known bucket refilled to ``now``, sorted by key."""
        return [(key, self.peek(key, now)) for key in sorted(self._states)]


def simulate(
    limiter: TokenBucketLimiter,
    requests: Iterable[Mapping[str, object]],
) -> list[Decision]:
    """Replay request records through ``limiter`` in deterministic order.

    Each record is a mapping with a string ``key``, a numeric ``at`` timestamp
    and an optional numeric ``cost`` (default ``1``).  Records are processed
    by ascending ``at``; ties keep their input order.  Every record is
    validated before any is applied, so a malformed record leaves the limiter
    untouched.  Errors name the offending record index.
    """
    parsed: list[tuple[float, int, str, float]] = []
    for index, record in enumerate(requests):
        if not isinstance(record, Mapping):
            raise TypeError(f"request {index} must be a mapping")
        unknown = set(record) - {"key", "at", "cost"}
        if unknown:
            raise ValueError(f"request {index} has unknown fields: {sorted(map(str, unknown))}")
        if "key" not in record or "at" not in record:
            raise ValueError(f"request {index} must have 'key' and 'at'")
        key, at, cost = record["key"], record["at"], record.get("cost", 1)
        try:
            _require_key(key)
            _require_finite("at", at)
            _validate_cost(cost, limiter.config_for(key))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"request {index}: {exc}") from None
        parsed.append((float(at), index, key, float(cost)))
    parsed.sort(key=lambda item: (item[0], item[1]))
    return [limiter.try_acquire(key, at, cost) for at, _, key, cost in parsed]


def _require_finite(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _require_positive(name: str, value: object) -> None:
    _require_finite(name, value)
    if value <= 0:  # type: ignore[operator]
        raise ValueError(f"{name} must be > 0")


def _require_key(key: object) -> None:
    if not isinstance(key, str):
        raise TypeError("key must be a string")
    if not key.strip():
        raise ValueError("key must be a non-empty string")


def _validate_cost(cost: object, config: BucketConfig) -> None:
    _require_positive("cost", cost)
    if cost > config.capacity:  # type: ignore[operator]
        raise ValueError("cost must not exceed bucket capacity")
