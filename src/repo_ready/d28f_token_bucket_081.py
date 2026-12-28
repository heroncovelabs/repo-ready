"""Deterministic multi-key token bucket rate limiter (variant d28f-081).

Each key owns an independent bucket that holds at most ``capacity`` tokens
(the burst ceiling) and refills continuously at ``refill_rate`` tokens per
second.  Time is never read from a clock: every call takes an explicit
``now`` timestamp in seconds, so results are fully reproducible.

Buckets start full the first time a key is seen.  Timestamps for a key must
never move backwards.  Batches of requests are processed in timestamp order,
with ties broken by their position in the input, and snapshots are sorted by
key so output ordering never depends on insertion order.

Invalid input raises ``TypeError`` for wrong types and ``ValueError`` for
out-of-range values.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_STATE_FIELDS = ("key", "tokens", "updated_at")


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(value: object, name: str) -> float:
    number = _number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _non_negative(value: object, name: str) -> float:
    number = _number(value, name)
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("key must be a string")
    if not value.strip():
        raise ValueError("key must not be empty")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate shared by every bucket of a limiter."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive(self.capacity, "capacity"))
        object.__setattr__(
            self, "refill_rate", _positive(self.refill_rate, "refill_rate")
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens available in one bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _non_negative(self.tokens, "tokens"))
        object.__setattr__(
            self, "updated_at", _number(self.updated_at, "updated_at")
        )


@dataclass(frozen=True)
class Request:
    """A request for ``cost`` tokens from ``key``'s bucket at time ``at``."""

    key: str
    at: float
    cost: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", _key(self.key))
        object.__setattr__(self, "at", _number(self.at, "at"))
        object.__setattr__(self, "cost", _positive(self.cost, "cost"))


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt.

    ``wait_seconds`` is ``0.0`` when the request was allowed, otherwise the
    time until enough tokens will have refilled for the same cost.
    """

    key: str
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _number(now, "now")
    if now < state.updated_at:
        raise ValueError("now must not be earlier than updated_at")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(tokens: float, cost: float, config: BucketConfig) -> float:
    """Return seconds until a bucket holding ``tokens`` can pay ``cost``.

    Raises ``ValueError`` when ``cost`` exceeds the burst ceiling, because
    such a request could never succeed.
    """
    tokens = _non_negative(tokens, "tokens")
    cost = _positive(cost, "cost")
    if cost > config.capacity:
        raise ValueError("cost must not exceed capacity")
    deficit = cost - tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Independent token buckets keyed by string, sharing one config."""

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        self._config = config
        self._states: dict[str, BucketState] = {}

    @property
    def config(self) -> BucketConfig:
        return self._config

    def _current(self, key: str, now: float) -> BucketState:
        key = _key(key)
        now = _number(now, "now")
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=self._config.capacity, updated_at=now)
        return refill(state, self._config, now)

    def available(self, key: str, now: float) -> float:
        """Return the tokens ``key`` would hold at ``now`` without consuming."""
        return self._current(key, now).tokens

    def estimate_wait(self, key: str, now: float, cost: float = 1.0) -> float:
        """Return seconds from ``now`` until ``key`` can pay ``cost``."""
        return wait_time(self._current(key, now).tokens, cost, self._config)

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> Decision:
        """Consume ``cost`` tokens from ``key`` at ``now`` if available.

        The bucket's refill is recorded even when the request is denied.
        """
        state = self._current(key, now)
        wait = wait_time(state.tokens, cost, self._config)
        allowed = wait == 0.0
        if allowed:
            state = BucketState(tokens=state.tokens - cost, updated_at=state.updated_at)
        self._states[key] = state
        return Decision(
            key=key,
            allowed=allowed,
            tokens_remaining=state.tokens,
            wait_seconds=wait,
        )

    def process(self, requests: Iterable[Request]) -> list[Decision]:
        """Apply ``requests`` in ``(at, input position)`` order.

        Decisions are returned in that processing order.
        """
        batch = list(requests)
        for request in batch:
            if not isinstance(request, Request):
                raise TypeError("requests must contain Request objects")
        ordered = sorted(enumerate(batch), key=lambda item: (item[1].at, item[0]))
        return [
            self.try_acquire(request.key, request.at, request.cost)
            for _, request in ordered
        ]

    def snapshot(self) -> list[tuple[str, BucketState]]:
        """Return every tracked bucket sorted by key."""
        return sorted(self._states.items())

    def load(self, records: Iterable[Mapping[str, object]]) -> None:
        """Replace all buckets with ``records`` of ``key``/``tokens``/``updated_at``.

        Records are validated in full before any state changes, so a
        malformed record leaves the limiter untouched.
        """
        states: dict[str, BucketState] = {}
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise TypeError(f"record {index} must be a mapping")
            missing = [name for name in _STATE_FIELDS if name not in record]
            if missing:
                raise ValueError(f"record {index} is missing {', '.join(missing)}")
            key = _key(record["key"])
            if key in states:
                raise ValueError(f"record {index} duplicates an earlier key")
            state = BucketState(
                tokens=record["tokens"], updated_at=record["updated_at"]
            )
            if state.tokens > self._config.capacity:
                raise ValueError(f"record {index} tokens exceed capacity")
            states[key] = state
        self._states = states
