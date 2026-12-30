"""Deterministic multi-key token bucket rate limiter (variant d30a-021).

Time is always supplied by the caller, so every result is reproducible: no
clocks are read and no randomness is used. Each key owns an independent
bucket that starts full, refills continuously at ``refill_rate`` tokens per
second and never holds more than ``capacity`` tokens (the burst ceiling).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BucketConfig",
    "BucketState",
    "Decision",
    "Request",
    "TokenBucketLimiter",
    "parse_requests",
    "refill",
    "simulate",
    "wait_time",
]

_RECORD_FIELDS = frozenset({"key", "at", "cost"})


def _check_number(name: str, value: object, *, positive: bool = False) -> float:
    """Return ``value`` as a float, refusing bools, non-numbers and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and number <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if not positive and number < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return number


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key or key.strip() != key:
        raise ValueError(f"key must be non-empty without surrounding whitespace, got {key!r}")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and refill speed (tokens per second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _check_number("capacity", self.capacity, positive=True))
        object.__setattr__(
            self, "refill_rate", _check_number("refill_rate", self.refill_rate, positive=True)
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens held by one bucket as of ``updated_at`` (seconds)."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _check_number("tokens", self.tokens))
        object.__setattr__(self, "updated_at", _check_number("updated_at", self.updated_at))


@dataclass(frozen=True)
class Request:
    """One validated request for ``cost`` tokens from ``key`` at time ``at``."""

    key: str
    at: float
    cost: float = 1.0

    def __post_init__(self) -> None:
        _check_key(self.key)
        object.__setattr__(self, "at", _check_number("at", self.at))
        object.__setattr__(self, "cost", _check_number("cost", self.cost, positive=True))


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquisition attempt.

    ``retry_after`` is 0.0 when the request was allowed, otherwise the number
    of seconds until enough tokens will have accumulated.
    """

    key: str
    at: float
    cost: float
    allowed: bool
    remaining: float
    retry_after: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _check_number("now", now)
    if now < state.updated_at:
        raise ValueError(f"now ({now!r}) is earlier than last update ({state.updated_at!r})")
    if state.tokens > config.capacity:
        raise ValueError(f"tokens ({state.tokens!r}) exceed capacity ({config.capacity!r})")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(tokens: float, cost: float, config: BucketConfig) -> float:
    """Seconds until a bucket holding ``tokens`` can pay ``cost``."""
    tokens = _check_number("tokens", tokens)
    cost = _check_number("cost", cost, positive=True)
    if tokens > config.capacity:
        raise ValueError(f"tokens ({tokens!r}) exceed capacity ({config.capacity!r})")
    if cost > config.capacity:
        raise ValueError(f"cost ({cost!r}) exceeds burst ceiling ({config.capacity!r})")
    deficit = cost - tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Independent token buckets keyed by string, driven by caller-supplied time."""

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError(f"config must be a BucketConfig, got {type(config).__name__}")
        self._config = config
        self._states: dict[str, BucketState] = {}

    @property
    def config(self) -> BucketConfig:
        return self._config

    def _current(self, key: str, now: float) -> BucketState:
        key = _check_key(key)
        now = _check_number("now", now)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=self._config.capacity, updated_at=now)
        return refill(state, self._config, now)

    def peek(self, key: str, now: float) -> float:
        """Tokens available for ``key`` at ``now`` without changing any state."""
        return self._current(key, now).tokens

    def estimate_wait(self, key: str, now: float, cost: float = 1.0) -> float:
        """Seconds from ``now`` until ``key`` can pay ``cost``, without changing state."""
        return wait_time(self._current(key, now).tokens, cost, self._config)

    def acquire(self, key: str, now: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens from ``key`` at ``now``.

        A refused request still records the refill up to ``now`` so that time
        can never move backwards for that key.
        """
        state = self._current(key, now)
        delay = wait_time(state.tokens, cost, self._config)
        allowed = delay == 0.0
        tokens = state.tokens - cost if allowed else state.tokens
        self._states[key] = BucketState(tokens=tokens, updated_at=state.updated_at)
        return Decision(
            key=key,
            at=state.updated_at,
            cost=float(cost),
            allowed=allowed,
            remaining=tokens,
            retry_after=delay,
        )

    def snapshot(self) -> list[tuple[str, BucketState]]:
        """Stored bucket states sorted by key."""
        return sorted(self._states.items())


def parse_requests(records: Iterable[Mapping[str, object]]) -> list[Request]:
    """Validate raw records of the form ``{"key": str, "at": number, "cost"?: number}``."""
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    requests: list[Request] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        unknown = set(record) - _RECORD_FIELDS
        if unknown:
            raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
        missing = {"key", "at"} - set(record)
        if missing:
            raise ValueError(f"record {index} is missing fields: {sorted(missing)}")
        try:
            requests.append(Request(record["key"], record["at"], record.get("cost", 1.0)))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return requests


def simulate(config: BucketConfig, requests: Iterable[Request]) -> list[Decision]:
    """Replay ``requests`` on a fresh limiter in time order.

    Requests sharing a timestamp keep their input order, so the result is
    fully determined by the input.
    """
    limiter = TokenBucketLimiter(config)
    pending = list(requests)
    for request in pending:
        if not isinstance(request, Request):
            raise TypeError(f"requests must contain Request objects, got {type(request).__name__}")
    ordered = sorted(enumerate(pending), key=lambda item: (item[1].at, item[0]))
    return [limiter.acquire(request.key, request.at, request.cost) for _, request in ordered]
