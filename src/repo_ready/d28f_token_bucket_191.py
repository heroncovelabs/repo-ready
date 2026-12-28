"""Deterministic multi-key token bucket rate limiter (variant d28f-191).

Pure standard library.  Time is never read from a clock: every operation takes
an explicit ``now`` timestamp (seconds, any epoch), so results are fully
reproducible.

Each key owns a bucket described by a :class:`BucketConfig`:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_rate``: tokens added per second, capped at ``capacity``.

New buckets start full.  A request of ``cost`` tokens is allowed when the
refilled bucket holds at least ``cost`` tokens; otherwise it is denied and the
:class:`Decision` reports how many seconds to wait before it would succeed.

:func:`evaluate_requests` replays request records (mappings with ``key``,
``at`` and optional ``cost``) in chronological order, ties broken by input
order, and rejects malformed records with a :class:`ValueError` naming the
offending index.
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
    "evaluate_requests",
    "refill",
    "wait_time",
]


def _number(value: object, name: str) -> float:
    """Return ``value`` as a finite float or raise ``TypeError``/``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("key must be a non-empty string")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate (tokens per second) of a bucket."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        if _number(self.capacity, "capacity") <= 0:
            raise ValueError(f"capacity must be positive, got {self.capacity!r}")
        if _number(self.refill_rate, "refill_rate") <= 0:
            raise ValueError(f"refill_rate must be positive, got {self.refill_rate!r}")


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of timestamp ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        if _number(self.tokens, "tokens") < 0:
            raise ValueError(f"tokens must not be negative, got {self.tokens!r}")
        _number(self.updated_at, "updated_at")


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: tokens left and seconds to wait if denied."""

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    retry_after: float


def _validate_cost(cost: object, config: BucketConfig) -> float:
    value = _number(cost, "cost")
    if value <= 0:
        raise ValueError(f"cost must be positive, got {cost!r}")
    if value > config.capacity:
        raise ValueError(f"cost {cost!r} exceeds bucket capacity {config.capacity!r}")
    return value


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    moment = _number(now, "now")
    if moment < state.updated_at:
        raise ValueError(f"now {now!r} is earlier than last update {state.updated_at!r}")
    elapsed = moment - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=moment)


def wait_time(state: BucketState, config: BucketConfig, cost: float, now: float) -> float:
    """Return the seconds from ``now`` until ``cost`` tokens are available."""
    amount = _validate_cost(cost, config)
    current = refill(state, config, now)
    deficit = amount - current.tokens
    return deficit / config.refill_rate if deficit > 0 else 0.0


class TokenBucketLimiter:
    """Token buckets keyed by string, with optional per-key configurations."""

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        self._default = default
        self._overrides: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig")
            self._overrides[_key(key)] = config
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        return self._overrides.get(_key(key), self._default)

    def _current(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=_number(now, "now"))
        return refill(state, config, now)

    def peek(self, key: str, now: float) -> float:
        """Return the tokens ``key`` would hold at ``now`` without consuming."""
        return self._current(key, now).tokens

    def estimate_wait(self, key: str, now: float, cost: float = 1) -> float:
        """Return the seconds ``key`` must wait at ``now`` to afford ``cost``."""
        config = self.config_for(key)
        return wait_time(self._current(key, now), config, cost, now)

    def acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Try to take ``cost`` tokens from ``key`` at ``now``."""
        config = self.config_for(key)
        amount = _validate_cost(cost, config)
        state = self._current(key, now)
        allowed = state.tokens >= amount
        if allowed:
            state = BucketState(tokens=state.tokens - amount, updated_at=state.updated_at)
        self._states[key] = state
        retry_after = 0.0 if allowed else (amount - state.tokens) / config.refill_rate
        return Decision(
            key=key,
            at=state.updated_at,
            cost=amount,
            allowed=allowed,
            tokens_remaining=state.tokens,
            retry_after=retry_after,
        )

    def snapshot(self, now: float) -> list[tuple[str, float]]:
        """Return ``(key, tokens)`` for every seen key at ``now``, sorted by key."""
        return [(key, self.peek(key, now)) for key in sorted(self._states)]


def evaluate_requests(
    records: Iterable[Mapping[str, object]],
    default: BucketConfig,
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Replay request records chronologically and return one decision each.

    Records are processed by ``at``, ties keeping input order; the returned
    decisions follow that processing order.
    """
    limiter = TokenBucketLimiter(default, overrides)
    parsed: list[tuple[float, int, str, float]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping")
        if "key" not in record or "at" not in record:
            raise ValueError(f"record {index} must have 'key' and 'at'")
        try:
            key = _key(record["key"])
            at = _number(record["at"], "at")
            cost = _validate_cost(record.get("cost", 1), limiter.config_for(key))
        except (TypeError, ValueError) as error:
            raise ValueError(f"record {index}: {error}") from error
        parsed.append((at, index, key, cost))
    parsed.sort(key=lambda item: (item[0], item[1]))
    return [limiter.acquire(key, at, cost) for at, _, key, cost in parsed]
