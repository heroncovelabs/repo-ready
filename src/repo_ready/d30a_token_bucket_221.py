"""Deterministic multi-key token bucket rate limiter (variant d30a-221).

Each key owns an independent bucket that holds at most ``capacity`` tokens
(the burst ceiling) and refills continuously at ``refill_rate`` tokens per
second.  Time is never read from a clock: every call receives an explicit
``now`` timestamp, so results are fully reproducible.  Timestamps for a key
must not move backwards.

``process_requests`` replays a batch of request records in timestamp order
(ties keep their input order) and returns one :class:`Decision` per record.
Invalid values raise ``TypeError`` or ``ValueError``; booleans and non-finite
numbers are never accepted as numbers.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# Absorbs float rounding so that waiting exactly ``wait_time`` seconds is
# always enough to acquire the requested tokens.
_EPSILON = 1e-9

_RECORD_FIELDS = frozenset({"key", "at", "cost"})


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate shared by every bucket of a limiter."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        _check_positive("capacity", self.capacity)
        _check_positive("refill_rate", self.refill_rate)


@dataclass(frozen=True)
class BucketState:
    """Tokens held by one bucket as of ``updated_at``."""

    tokens: float
    updated_at: float


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt.

    ``remaining`` is the token count after the attempt and ``wait_seconds`` is
    how long the caller must wait before the same request would succeed
    (``0.0`` when it was allowed).
    """

    key: str
    at: float
    cost: float
    allowed: bool
    remaining: float
    wait_seconds: float


def refill(tokens: float, elapsed: float, config: BucketConfig) -> float:
    """Return ``tokens`` after ``elapsed`` seconds of refill, capped at capacity."""
    _check_non_negative("tokens", tokens)
    _check_non_negative("elapsed", elapsed)
    if tokens > config.capacity:
        raise ValueError("tokens must not exceed capacity")
    return float(min(config.capacity, tokens + elapsed * config.refill_rate))


def wait_time(tokens: float, cost: float, config: BucketConfig) -> float:
    """Return the seconds needed until a bucket holding ``tokens`` can pay ``cost``."""
    _check_non_negative("tokens", tokens)
    if tokens > config.capacity:
        raise ValueError("tokens must not exceed capacity")
    _check_cost(cost, config)
    deficit = cost - tokens
    if deficit <= _EPSILON:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Independent token buckets keyed by string; new keys start full."""

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        self._config = config
        self._buckets: dict[str, BucketState] = {}

    @property
    def config(self) -> BucketConfig:
        return self._config

    def peek(self, key: str, now: float) -> float:
        """Return the tokens ``key`` would hold at ``now`` without changing state."""
        return self._advance(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Return the seconds from ``now`` until ``key`` can pay ``cost``."""
        return wait_time(self.peek(key, now), cost, self._config)

    def acquire(self, key: str, now: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens from ``key`` at ``now``.

        The bucket is refilled up to ``now`` whether or not the request is
        allowed; tokens are only deducted when it is.
        """
        cost = _check_cost(cost, self._config)
        state = self._advance(key, now)
        wait = wait_time(state.tokens, cost, self._config)
        allowed = wait == 0.0
        tokens = max(0.0, state.tokens - cost) if allowed else state.tokens
        self._buckets[key] = BucketState(tokens=tokens, updated_at=state.updated_at)
        return Decision(
            key=key,
            at=state.updated_at,
            cost=cost,
            allowed=allowed,
            remaining=tokens,
            wait_seconds=wait,
        )

    def reset(self, key: str) -> None:
        """Forget ``key`` so its next use starts with a full bucket."""
        _check_key(key)
        self._buckets.pop(key, None)

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """Return every tracked bucket sorted by key."""
        return tuple(sorted(self._buckets.items()))

    def _advance(self, key: str, now: float) -> BucketState:
        _check_key(key)
        now = _check_non_negative("now", now)
        state = self._buckets.get(key)
        if state is None:
            return BucketState(tokens=float(self._config.capacity), updated_at=now)
        if now < state.updated_at:
            raise ValueError("now must not be earlier than the last update for the key")
        tokens = refill(state.tokens, now - state.updated_at, self._config)
        return BucketState(tokens=tokens, updated_at=now)


def process_requests(
    config: BucketConfig, records: Iterable[Mapping[str, object]]
) -> list[Decision]:
    """Replay request records against a fresh limiter and return the decisions.

    Each record is a mapping with a ``key`` (str), an ``at`` timestamp and an
    optional ``cost`` (default ``1``); no other fields are allowed.  Every
    record is validated before any is applied.  Records are processed in
    ascending ``at`` order, ties keeping their input order, and the decisions
    are returned in that processing order.
    """
    limiter = TokenBucketLimiter(config)
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings, not a single value")
    parsed = [_parse_record(index, record, config) for index, record in enumerate(records)]
    parsed.sort(key=lambda item: item[1])
    return [limiter.acquire(key, at, cost) for key, at, cost in parsed]


def _parse_record(
    index: int, record: object, config: BucketConfig
) -> tuple[str, float, float]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping")
    unknown = set(record) - _RECORD_FIELDS
    if unknown:
        raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
    for name in ("key", "at"):
        if name not in record:
            raise ValueError(f"record {index} is missing field {name!r}")
    key, at, cost = record["key"], record["at"], record.get("cost", 1)
    try:
        return _check_key(key), _check_non_negative("at", at), _check_cost(cost, config)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"record {index}: {exc}") from None


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError("key must be a string")
    if not key or key != key.strip():
        raise ValueError("key must be non-empty without surrounding whitespace")
    return key


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_positive(name: str, value: object) -> float:
    number = _check_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return number


def _check_non_negative(name: str, value: object) -> float:
    number = _check_number(name, value)
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def _check_cost(cost: object, config: BucketConfig) -> float:
    number = _check_positive("cost", cost)
    if number > config.capacity:
        raise ValueError("cost must not exceed the bucket capacity")
    return number
