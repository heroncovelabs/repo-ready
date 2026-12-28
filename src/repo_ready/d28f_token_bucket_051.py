"""Deterministic multi-key token bucket rate limiter (variant d28f-051).

Pure standard library.  Time is never read from a clock: every call takes an
explicit ``now`` timestamp in seconds, so results are fully reproducible.

Each key owns an independent bucket that starts full.  A bucket holds at most
``capacity`` tokens (the burst ceiling) and regains ``refill_rate`` tokens per
second, capped at the ceiling:

    tokens(now) = min(capacity, tokens(then) + (now - then) * refill_rate)

A request of ``cost`` tokens is allowed when the refilled bucket holds at
least ``cost`` tokens; otherwise it is denied and ``retry_after`` reports the
seconds until enough tokens will have accumulated:

    retry_after = (cost - tokens(now)) / refill_rate

:func:`simulate` replays request records (mappings with ``key``, ``at`` and an
optional ``cost``) in timestamp order, breaking ties by input position, and
rejects malformed records with a :class:`ValueError` naming the record index.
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
    "simulate",
    "wait_time",
]


def _number(value: object, name: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def _non_negative(value: object, name: str) -> float:
    number = _number(value, name)
    if number < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return number


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("key must be a non-empty string")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (tokens) and refill rate (tokens per second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive(self.capacity, "capacity"))
        object.__setattr__(
            self, "refill_rate", _positive(self.refill_rate, "refill_rate")
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens held by one bucket as of the ``updated_at`` timestamp."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _non_negative(self.tokens, "tokens"))
        object.__setattr__(
            self, "updated_at", _non_negative(self.updated_at, "updated_at")
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt for ``key`` at time ``at``."""

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    retry_after: float


def _validate_cost(cost: object, config: BucketConfig) -> float:
    value = _positive(cost, "cost")
    if value > config.capacity:
        raise ValueError(
            f"cost {value!r} exceeds burst capacity {config.capacity!r}"
        )
    return value


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    moment = _non_negative(now, "now")
    if moment < state.updated_at:
        raise ValueError(
            f"now {moment!r} is earlier than last update {state.updated_at!r}"
        )
    elapsed = moment - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=moment)


def wait_time(
    state: BucketState, config: BucketConfig, cost: float, now: float
) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (0 if ready)."""
    needed = _validate_cost(cost, config)
    current = refill(state, config, now)
    if current.tokens >= needed:
        return 0.0
    return (needed - current.tokens) / config.refill_rate


class TokenBucketLimiter:
    """Independent token buckets per key sharing one :class:`BucketConfig`."""

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        self._config = config
        self._states: dict[str, BucketState] = {}

    @property
    def config(self) -> BucketConfig:
        return self._config

    def _current(self, key: str, now: float) -> BucketState:
        state = self._states.get(key)
        if state is None:
            moment = _non_negative(now, "now")
            return BucketState(tokens=self._config.capacity, updated_at=moment)
        return refill(state, self._config, now)

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> Decision:
        """Spend ``cost`` tokens from ``key``'s bucket if enough are held."""
        name = _key(key)
        needed = _validate_cost(cost, self._config)
        state = self._current(name, now)
        allowed = state.tokens >= needed
        if allowed:
            state = BucketState(
                tokens=state.tokens - needed, updated_at=state.updated_at
            )
            retry_after = 0.0
        else:
            retry_after = (needed - state.tokens) / self._config.refill_rate
        self._states[name] = state
        return Decision(
            key=name,
            at=state.updated_at,
            cost=needed,
            allowed=allowed,
            tokens_remaining=state.tokens,
            retry_after=retry_after,
        )

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Seconds until ``key`` could afford ``cost``; does not mutate state."""
        name = _key(key)
        needed = _validate_cost(cost, self._config)
        state = self._current(name, now)
        return wait_time(state, self._config, needed, state.updated_at)

    def snapshot(self, now: float) -> list[tuple[str, float]]:
        """Refilled token counts for every seen key, sorted by key."""
        return [
            (key, refill(self._states[key], self._config, now).tokens)
            for key in sorted(self._states)
        ]


def _parse_record(index: int, record: object) -> tuple[float, str, float]:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping")
    missing = [field for field in ("key", "at") if field not in record]
    if missing:
        raise ValueError(f"record {index} is missing {', '.join(missing)}")
    try:
        key = _key(record["key"])
        at = _non_negative(record["at"], "at")
        cost = _positive(record.get("cost", 1.0), "cost")
    except (TypeError, ValueError) as error:
        raise ValueError(f"record {index}: {error}") from error
    return at, key, cost


def simulate(
    config: BucketConfig, records: Iterable[Mapping[str, object]]
) -> list[Decision]:
    """Replay request records through a fresh limiter in timestamp order.

    Records are sorted by ``at`` with ties kept in input order; an empty input
    yields an empty list.  Every record is validated before any is replayed.
    """
    limiter = TokenBucketLimiter(config)
    parsed = [_parse_record(index, record) for index, record in enumerate(records)]
    for index, (_, _, cost) in enumerate(parsed):
        if cost > config.capacity:
            raise ValueError(
                f"record {index}: cost {cost!r} exceeds burst capacity "
                f"{config.capacity!r}"
            )
    ordered = sorted(parsed, key=lambda item: item[0])
    return [limiter.try_acquire(key, at, cost) for at, key, cost in ordered]
