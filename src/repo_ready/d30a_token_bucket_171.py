"""Deterministic multi-key token bucket rate limiter (variant d30a-171).

Pure standard library.  Every key owns an independent bucket described by a
:class:`BucketConfig`:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_rate``: tokens added per second, capped at ``capacity``.

A bucket starts full the first time its key is seen.  Time is never read from
a clock: every call takes an explicit ``now`` (seconds, finite and
non-negative), and ``now`` may not move backwards for a key, so results are
fully reproducible.

:func:`refill` and :func:`wait_seconds` hold the bucket math as pure
functions.  :class:`TokenBucketLimiter` tracks the state of many keys, with
optional per-key configuration overrides.  :func:`process_requests` replays
request records (mappings with ``key``, ``at`` and an optional ``cost``) in
chronological order, ties keeping their input order.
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
    "wait_seconds",
]

_RECORD_FIELDS = frozenset({"key", "at", "cost"})


def _number(value: object, field: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return number


def _positive(value: object, field: str) -> float:
    number = _number(value, field)
    if number <= 0:
        raise ValueError(f"{field} must be positive, got {value!r}")
    return number


def _timestamp(value: object, field: str = "now") -> float:
    number = _number(value, field)
    if number < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return number


def _key(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"key must be a non-empty string, got {value!r}")
    if value != value.strip():
        raise ValueError(f"key must not have surrounding whitespace, got {value!r}")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity``) and ``refill_rate`` in tokens per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive(self.capacity, "capacity"))
        object.__setattr__(self, "refill_rate", _positive(self.refill_rate, "refill_rate"))


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of ``updated_at``."""

    tokens: float
    updated_at: float


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt.

    ``tokens_remaining`` is the balance after the attempt; ``wait_seconds`` is
    ``0.0`` when allowed, otherwise the delay until ``cost`` tokens are held.
    """

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def _check_cost(cost: object, config: BucketConfig) -> float:
    amount = _positive(cost, "cost")
    if amount > config.capacity:
        raise ValueError(f"cost {amount} exceeds the burst ceiling {config.capacity}")
    return amount


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at ``config.capacity``."""
    at = _timestamp(now)
    if at < state.updated_at:
        raise ValueError(f"now {at} is earlier than the last update {state.updated_at}")
    tokens = min(config.capacity, state.tokens + (at - state.updated_at) * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=at)


def wait_seconds(state: BucketState, config: BucketConfig, now: float, cost: float = 1) -> float:
    """Return the seconds from ``now`` until the bucket holds ``cost`` tokens."""
    amount = _check_cost(cost, config)
    current = refill(state, config, now)
    return max(0.0, (amount - current.tokens) / config.refill_rate)


class TokenBucketLimiter:
    """Independent token buckets per key, sharing a default configuration."""

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise ValueError(f"default must be a BucketConfig, got {default!r}")
        checked: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise ValueError(f"override for {key!r} must be a BucketConfig, got {config!r}")
            checked[_key(key)] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        return self._overrides.get(_key(key), self._default)

    def _current(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        at = _timestamp(now)
        state = self._states.get(key, BucketState(tokens=config.capacity, updated_at=at))
        return refill(state, config, at)

    def peek(self, key: str, now: float) -> float:
        """Return the tokens ``key`` holds at ``now`` without consuming any."""
        return self._current(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Return the seconds from ``now`` until ``key`` can afford ``cost``."""
        config = self.config_for(key)
        amount = _check_cost(cost, config)
        return wait_seconds(self._current(key, now), config, now, amount)

    def acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Consume ``cost`` tokens from ``key`` if available and report the outcome."""
        config = self.config_for(key)
        amount = _check_cost(cost, config)
        state = self._current(key, now)
        allowed = state.tokens >= amount
        if allowed:
            state = BucketState(tokens=state.tokens - amount, updated_at=state.updated_at)
        self._states[key] = state
        wait = 0.0 if allowed else (amount - state.tokens) / config.refill_rate
        return Decision(
            key=key,
            at=state.updated_at,
            cost=amount,
            allowed=allowed,
            tokens_remaining=state.tokens,
            wait_seconds=wait,
        )

    def snapshot(self) -> list[tuple[str, BucketState]]:
        """Return the tracked bucket states sorted by key."""
        return sorted(self._states.items())


def _parse_record(index: int, record: object) -> tuple[str, float, float]:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {record!r}")
    unknown = sorted(str(field) for field in record if field not in _RECORD_FIELDS)
    if unknown:
        raise ValueError(f"record {index} has unknown fields: {', '.join(unknown)}")
    for field in ("key", "at"):
        if field not in record:
            raise ValueError(f"record {index} is missing {field!r}")
    try:
        return (
            _key(record["key"]),
            _timestamp(record["at"], "at"),
            _positive(record.get("cost", 1), "cost"),
        )
    except ValueError as error:
        raise ValueError(f"record {index}: {error}") from None


def process_requests(
    records: Iterable[Mapping[str, object]],
    default: BucketConfig,
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Replay request records through a fresh limiter in chronological order.

    All records are validated before any is applied; ties on ``at`` keep their
    input order.  Returns one :class:`Decision` per record in replay order.
    """
    parsed = [_parse_record(index, record) for index, record in enumerate(records)]
    limiter = TokenBucketLimiter(default, overrides)
    for key, _, cost in parsed:
        if cost > limiter.config_for(key).capacity:
            raise ValueError(f"cost {cost} for {key!r} exceeds its burst ceiling")
    ordered = sorted(parsed, key=lambda item: item[1])
    return [limiter.acquire(key, at, cost) for key, at, cost in ordered]
