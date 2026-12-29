"""Deterministic multi-key token bucket rate limiter (variant d29a-041).

Every key owns an independent bucket that starts full at ``capacity`` tokens
(the burst ceiling) and refills continuously at ``refill_rate`` tokens per
second, never exceeding the ceiling.  Time is never read from a clock: every
call takes an explicit ``now`` timestamp in seconds, so results are fully
reproducible.  Timestamps for a key must not move backwards.

``process_requests`` replays a batch of request records (mappings with
``key``, ``at`` and optional ``cost``) in ``(at, input position)`` order and
returns one :class:`Decision` per record in that same order.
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
    "process_requests",
    "refill",
    "wait_time",
]

_RECORD_FIELDS = frozenset({"key", "at", "cost"})


def _number(value: object, name: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(value: object, name: str) -> float:
    result = _number(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return result


def _non_negative(value: object, name: str) -> float:
    result = _number(value, name)
    if result < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return result


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a string, got {type(value).__name__}")
    if not value or value.strip() != value:
        raise ValueError(
            f"key must be non-empty without surrounding whitespace, got {value!r}"
        )
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and refill speed (tokens/second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive(self.capacity, "capacity"))
        object.__setattr__(
            self, "refill_rate", _positive(self.refill_rate, "refill_rate")
        )


@dataclass(frozen=True)
class BucketState:
    """Token count of one bucket as of timestamp ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _non_negative(self.tokens, "tokens"))
        object.__setattr__(
            self, "updated_at", _non_negative(self.updated_at, "updated_at")
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt.

    ``wait_seconds`` is ``0.0`` when allowed, otherwise the time until the
    bucket holds enough tokens for the requested cost.
    """

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def _validate_cost(cost: object, config: BucketConfig) -> float:
    result = _positive(cost, "cost")
    if result > config.capacity:
        raise ValueError(
            f"cost {cost!r} exceeds bucket capacity {config.capacity!r}"
        )
    return result


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _non_negative(now, "now")
    if now < state.updated_at:
        raise ValueError(
            f"now {now!r} is earlier than last update {state.updated_at!r}"
        )
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(tokens: float, cost: float, config: BucketConfig) -> float:
    """Seconds until a bucket holding ``tokens`` can pay ``cost``."""
    tokens = _non_negative(tokens, "tokens")
    cost = _validate_cost(cost, config)
    deficit = cost - tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Independent token buckets keyed by string, sharing one default config.

    ``overrides`` assigns a different :class:`BucketConfig` to specific keys.
    """

    def __init__(
        self,
        config: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        if overrides is not None and not isinstance(overrides, Mapping):
            raise TypeError("overrides must be a mapping")
        checked: dict[str, BucketConfig] = {}
        for key, override in (overrides or {}).items():
            if not isinstance(override, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig")
            checked[_key(key)] = override
        self._config = config
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        return self._overrides.get(_key(key), self._config)

    def _state_at(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(
                tokens=config.capacity, updated_at=_non_negative(now, "now")
            )
        return refill(state, config, now)

    def peek(self, key: str, now: float) -> float:
        """Tokens available to ``key`` at ``now`` without changing state."""
        return self._state_at(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Seconds from ``now`` until ``key`` can pay ``cost``."""
        state = self._state_at(key, now)
        return wait_time(state.tokens, cost, self.config_for(key))

    def acquire(self, key: str, now: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens from ``key``'s bucket at ``now``.

        A denied attempt still records the refill up to ``now``.
        """
        config = self.config_for(key)
        cost = _validate_cost(cost, config)
        state = self._state_at(key, now)
        allowed = state.tokens >= cost
        tokens = state.tokens - cost if allowed else state.tokens
        self._states[key] = BucketState(tokens=tokens, updated_at=state.updated_at)
        return Decision(
            key=key,
            at=state.updated_at,
            cost=cost,
            allowed=allowed,
            tokens_remaining=tokens,
            wait_seconds=0.0 if allowed else wait_time(tokens, cost, config),
        )

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """Recorded bucket states sorted by key."""
        return tuple(sorted(self._states.items()))


def _parse_record(
    index: int, record: object, limiter: TokenBucketLimiter
) -> tuple[str, float, float]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping")
    unknown = set(record) - _RECORD_FIELDS
    if unknown:
        names = ", ".join(sorted(map(repr, unknown)))
        raise ValueError(f"record {index} has unknown fields: {names}")
    for field in ("key", "at"):
        if field not in record:
            raise ValueError(f"record {index} is missing {field!r}")
    try:
        key = _key(record["key"])
        at = _non_negative(record["at"], "at")
        cost = _validate_cost(record.get("cost", 1.0), limiter.config_for(key))
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"record {index}: {exc}") from None
    return key, at, cost


def process_requests(
    config: BucketConfig,
    records: Iterable[Mapping[str, object]],
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Replay ``records`` through a fresh limiter in ``(at, position)`` order.

    All records are validated before any is processed; an empty input yields
    an empty list.
    """
    limiter = TokenBucketLimiter(config, overrides)
    parsed = [
        _parse_record(index, record, limiter)
        for index, record in enumerate(records)
    ]
    ordered = sorted(enumerate(parsed), key=lambda item: (item[1][1], item[0]))
    return [limiter.acquire(key, at, cost) for _, (key, at, cost) in ordered]
