"""Deterministic multi-key token bucket rate limiter (variant d28f-231).

Pure standard library.  Every bucket shares one :class:`BucketConfig`:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_rate``: tokens added per second, capped at ``capacity``.

Time is never read from a clock; callers inject ``now`` (seconds, any epoch),
so results are reproducible.  A new key starts with a full bucket at the time
it is first seen, and time may not move backwards for a key.

:func:`refill` and :func:`wait_time` are the underlying pure math,
:class:`TokenBucketLimiter` tracks buckets per key, and :func:`simulate`
replays a batch of request records in a deterministic order.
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


def _number(value: object, field: str, *, positive: bool = False) -> float:
    """Return ``value`` as a finite float, rejecting bools and negatives."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if number < 0 or (positive and number == 0):
        bound = "positive" if positive else "non-negative"
        raise ValueError(f"{field} must be {bound}, got {value!r}")
    return number


def _key(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"key must be a non-empty string, got {value!r}")
    return value.strip()


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate (tokens per second) shared by all keys."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _number(self.capacity, "capacity", positive=True))
        object.__setattr__(
            self, "refill_rate", _number(self.refill_rate, "refill_rate", positive=True)
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens held by ``key`` as of time ``updated_at``."""

    key: str
    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", _key(self.key))
        object.__setattr__(self, "tokens", _number(self.tokens, "tokens"))
        object.__setattr__(self, "updated_at", _number(self.updated_at, "updated_at"))


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt.

    ``wait_seconds`` is ``0.0`` when allowed, otherwise the time until enough
    tokens will have refilled for the same cost.
    """

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, never exceeding the burst ceiling."""
    now = _number(now, "now")
    if now < state.updated_at:
        raise ValueError(
            f"time moved backwards for {state.key!r}: {now} < {state.updated_at}"
        )
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(key=state.key, tokens=tokens, updated_at=now)


def wait_time(state: BucketState, config: BucketConfig, cost: float = 1) -> float:
    """Seconds from ``state.updated_at`` until ``cost`` tokens are available.

    Raises :class:`ValueError` if ``cost`` exceeds the burst ceiling, since
    such a request can never succeed.
    """
    cost = _number(cost, "cost")
    if cost > config.capacity:
        raise ValueError(f"cost {cost} exceeds burst capacity {config.capacity}")
    deficit = cost - state.tokens
    return deficit / config.refill_rate if deficit > 0 else 0.0


class TokenBucketLimiter:
    """Independent token buckets per key, all sharing one :class:`BucketConfig`."""

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        self.config = config
        self._states: dict[str, BucketState] = {}

    def _state_at(self, key: str, now: float) -> BucketState:
        state = self._states.get(key)
        if state is None:
            return BucketState(key=key, tokens=self.config.capacity, updated_at=_number(now, "now"))
        return refill(state, self.config, now)

    def peek(self, key: str, now: float) -> BucketState:
        """Return the bucket for ``key`` as of ``now`` without consuming tokens."""
        return self._state_at(_key(key), now)

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds from ``now`` until ``key`` can afford ``cost`` tokens."""
        return wait_time(self.peek(key, now), self.config, cost)

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Consume ``cost`` tokens from ``key`` at ``now`` if available."""
        state = self.peek(key, now)
        wait = wait_time(state, self.config, cost)
        allowed = wait == 0.0
        if allowed:
            state = BucketState(state.key, state.tokens - float(cost), state.updated_at)
        self._states[state.key] = state
        return Decision(
            key=state.key,
            at=state.updated_at,
            cost=float(cost),
            allowed=allowed,
            tokens_remaining=state.tokens,
            wait_seconds=wait,
        )

    def snapshot(self) -> tuple[BucketState, ...]:
        """Return every tracked bucket as last updated, sorted by key."""
        return tuple(self._states[key] for key in sorted(self._states))


def simulate(
    requests: Iterable[Mapping[str, object]], config: BucketConfig
) -> list[Decision]:
    """Replay request records through a fresh limiter.

    Each record is a mapping with ``key`` (non-empty string), ``at`` (seconds)
    and an optional ``cost`` (default ``1``).  Records are processed by time,
    then key, then input position, so the result does not depend on how
    simultaneous requests for different keys were interleaved.  All records
    are validated before any is processed.
    """
    parsed: list[tuple[float, str, int, float]] = []
    for index, record in enumerate(requests):
        if not isinstance(record, Mapping):
            raise ValueError(f"request {index} must be a mapping, got {record!r}")
        if "key" not in record or "at" not in record:
            raise ValueError(f"request {index} requires 'key' and 'at'")
        key = _key(record["key"])
        at = _number(record["at"], f"request {index} at")
        cost = _number(record.get("cost", 1), f"request {index} cost")
        if cost > config.capacity:
            raise ValueError(
                f"request {index} cost {cost} exceeds burst capacity {config.capacity}"
            )
        parsed.append((at, key, index, cost))

    limiter = TokenBucketLimiter(config)
    return [limiter.try_acquire(key, at, cost) for at, key, _, cost in sorted(parsed)]
