"""Deterministic multi-key token bucket rate limiter (variant d28f-141).

Every bucket holds at most ``capacity`` tokens (the burst ceiling) and gains
``refill_rate`` tokens per second of elapsed time.  No wall clock is ever
read: callers pass the current time explicitly, so identical inputs always
produce identical decisions.

Times must never move backwards for a key; a request whose cost exceeds the
burst ceiling can never succeed and is rejected as invalid input.
``replay`` validates a sequence of request records and returns one
``Decision`` per record, and ``TokenBucketLimiter.snapshot`` lists buckets
sorted by key for stable output.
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
    "replay",
    "wait_time",
]

_FIELDS = frozenset({"key", "at", "cost"})


def _number(value: object, name: str, *, positive: bool = False) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and result <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if result < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return result


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError("key must be a non-empty string")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate shared by every bucket of a limiter."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "capacity", _number(self.capacity, "capacity", positive=True)
        )
        object.__setattr__(
            self,
            "refill_rate",
            _number(self.refill_rate, "refill_rate", positive=True),
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens available in one bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _number(self.tokens, "tokens"))
        object.__setattr__(
            self, "updated_at", _number(self.updated_at, "updated_at")
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt.

    ``retry_after`` is ``0.0`` when the request was allowed, otherwise the
    number of seconds until enough tokens will have accumulated.
    """

    key: str
    allowed: bool
    remaining: float
    retry_after: float


def _check_cost(cost: object, config: BucketConfig) -> float:
    value = _number(cost, "cost", positive=True)
    if value > config.capacity:
        raise ValueError(
            f"cost {value!r} exceeds burst capacity {config.capacity!r}"
        )
    return value


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    at = _number(now, "now")
    if at < state.updated_at:
        raise ValueError(
            f"now {at!r} is earlier than last update {state.updated_at!r}"
        )
    if state.tokens > config.capacity:
        raise ValueError(
            f"tokens {state.tokens!r} exceed capacity {config.capacity!r}"
        )
    gained = (at - state.updated_at) * config.refill_rate
    return BucketState(min(config.capacity, state.tokens + gained), at)


def wait_time(
    state: BucketState, config: BucketConfig, now: float, cost: float = 1
) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (0 if ready)."""
    needed = _check_cost(cost, config)
    current = refill(state, config, now)
    deficit = needed - current.tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Independent token buckets keyed by string, sharing one config.

    Buckets are created lazily, full, on first use of a key.
    """

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        self._config = config
        self._buckets: dict[str, BucketState] = {}

    @property
    def config(self) -> BucketConfig:
        return self._config

    def _current(self, key: str, now: float) -> BucketState:
        state = self._buckets.get(key)
        if state is None:
            return BucketState(self._config.capacity, _number(now, "now"))
        return refill(state, self._config, now)

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Take ``cost`` tokens from ``key``'s bucket if enough are available.

        The bucket's refilled state is stored whether or not the request is
        allowed, so time for the key cannot later move backwards.
        """
        name = _key(key)
        needed = _check_cost(cost, self._config)
        state = self._current(name, now)
        if state.tokens >= needed:
            state = BucketState(state.tokens - needed, state.updated_at)
            self._buckets[name] = state
            return Decision(name, True, state.tokens, 0.0)
        self._buckets[name] = state
        retry = (needed - state.tokens) / self._config.refill_rate
        return Decision(name, False, state.tokens, retry)

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds until ``key`` could afford ``cost``; does not mutate state."""
        name = _key(key)
        state = self._buckets.get(name)
        if state is None:
            _check_cost(cost, self._config)
            _number(now, "now")
            return 0.0
        return wait_time(state, self._config, now, cost)

    def snapshot(self, now: float) -> list[tuple[str, BucketState]]:
        """Every known bucket refilled to ``now``, sorted by key."""
        return [
            (key, refill(self._buckets[key], self._config, now))
            for key in sorted(self._buckets)
        ]


def replay(
    config: BucketConfig, records: Iterable[Mapping[str, object]]
) -> list[Decision]:
    """Run request records through a fresh limiter, in the given order.

    Each record is a mapping with ``key`` and ``at`` and an optional ``cost``
    (default 1).  Malformed records raise ``ValueError`` naming the record's
    index; an empty input yields an empty list.
    """
    limiter = TokenBucketLimiter(config)
    decisions: list[Decision] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index}: expected a mapping")
        unknown = sorted(str(field) for field in record if field not in _FIELDS)
        if unknown:
            raise ValueError(f"record {index}: unknown fields {unknown}")
        missing = [field for field in ("key", "at") if field not in record]
        if missing:
            raise ValueError(f"record {index}: missing fields {missing}")
        try:
            decision = limiter.try_acquire(
                record["key"], record["at"], record.get("cost", 1)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"record {index}: {exc}") from exc
        decisions.append(decision)
    return decisions
