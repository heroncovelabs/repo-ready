"""Deterministic multi-key token bucket rate limiter (variant d28f-101).

Each key owns a bucket holding at most ``capacity`` tokens (the burst
ceiling).  Tokens refill continuously at ``refill_rate`` tokens per second and
a request costing ``cost`` tokens is allowed only when the bucket holds at
least that many.  When a request is denied the limiter reports how long the
caller must wait until enough tokens have accumulated.

The limiter never reads a clock: every operation takes an explicit ``now``
timestamp in seconds, so results are fully reproducible.  Timestamps for a
key must never decrease.  Snapshots and batch results are ordered
deterministically, and malformed state records or requests raise
``TypeError`` (wrong type) or ``ValueError`` (bad value) naming the field.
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
    "refill",
    "time_until_available",
]


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _non_negative(value: object, field: str) -> float:
    result = _number(value, field)
    if result < 0:
        raise ValueError(f"{field} must be >= 0")
    return result


def _positive(value: object, field: str) -> float:
    result = _number(value, field)
    if result <= 0:
        raise ValueError(f"{field} must be > 0")
    return result


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("key must be a string")
    if not value.strip():
        raise ValueError("key must be a non-empty string")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and ``refill_rate`` tokens/second.

    A ``refill_rate`` of zero means a bucket never refills once drained.
    """

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive(self.capacity, "capacity"))
        object.__setattr__(
            self, "refill_rate", _non_negative(self.refill_rate, "refill_rate")
        )


@dataclass(frozen=True)
class BucketState:
    """Token count of a bucket as of timestamp ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _non_negative(self.tokens, "tokens"))
        object.__setattr__(
            self, "updated_at", _non_negative(self.updated_at, "updated_at")
        )


@dataclass(frozen=True)
class Request:
    """A request for ``cost`` tokens from ``key`` at timestamp ``at``."""

    key: str
    at: float
    cost: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", _key(self.key))
        object.__setattr__(self, "at", _non_negative(self.at, "at"))
        object.__setattr__(self, "cost", _positive(self.cost, "cost"))


@dataclass(frozen=True)
class Decision:
    """Outcome of an acquire attempt.

    ``remaining`` is the token count left after the attempt and
    ``retry_after`` the seconds to wait before the same request would
    succeed (``0.0`` when allowed, ``math.inf`` when it never can).
    """

    key: str
    allowed: bool
    remaining: float
    retry_after: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _non_negative(now, "now")
    if now < state.updated_at:
        raise ValueError("now must not be earlier than updated_at")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def time_until_available(tokens: float, cost: float, config: BucketConfig) -> float:
    """Seconds until a bucket holding ``tokens`` can pay ``cost``.

    Returns ``0.0`` if it already can and ``math.inf`` if it never will
    because the bucket does not refill.  A ``cost`` above the burst ceiling
    can never be satisfied and raises ``ValueError``.
    """
    tokens = _non_negative(tokens, "tokens")
    cost = _positive(cost, "cost")
    if cost > config.capacity:
        raise ValueError("cost must not exceed capacity")
    deficit = cost - tokens
    if deficit <= 0:
        return 0.0
    if config.refill_rate == 0:
        return math.inf
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Token buckets keyed by string, sharing a default :class:`BucketConfig`.

    ``overrides`` assigns specific keys their own configuration.  Buckets are
    created lazily, starting full at the timestamp of their first use.
    """

    def __init__(
        self,
        config: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, Mapping):
            raise TypeError("overrides must be a mapping")
        for key, override in overrides.items():
            _key(key)
            if not isinstance(override, BucketConfig):
                raise TypeError("overrides values must be BucketConfig")
        self._config = config
        self._overrides = dict(overrides)
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        return self._overrides.get(_key(key), self._config)

    def _current(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=_non_negative(now, "now"))
        return refill(state, config, now)

    def available(self, key: str, now: float) -> float:
        """Return the tokens ``key`` holds at ``now`` without consuming any."""
        return self._current(_key(key), now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Return the seconds from ``now`` until ``key`` can pay ``cost``."""
        key = _key(key)
        state = self._current(key, now)
        return time_until_available(state.tokens, cost, self.config_for(key))

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> Decision:
        """Consume ``cost`` tokens from ``key`` at ``now`` if available.

        A denied request consumes nothing but still advances the bucket clock.
        """
        key = _key(key)
        config = self.config_for(key)
        state = self._current(key, now)
        retry_after = time_until_available(state.tokens, cost, config)
        allowed = retry_after == 0.0
        if allowed:
            state = BucketState(
                tokens=max(0.0, state.tokens - cost), updated_at=state.updated_at
            )
        self._states[key] = state
        return Decision(
            key=key, allowed=allowed, remaining=state.tokens, retry_after=retry_after
        )

    def process(self, requests: Iterable[Request]) -> list[Decision]:
        """Evaluate ``requests`` in timestamp order, ties kept in input order.

        Decisions are returned in that same processing order.  All requests
        are validated before any bucket changes.
        """
        batch = list(requests)
        for request in batch:
            if not isinstance(request, Request):
                raise TypeError("requests must contain Request objects")
        ordered = sorted(batch, key=lambda request: request.at)
        return [self.try_acquire(r.key, r.at, r.cost) for r in ordered]

    def snapshot(self) -> list[tuple[str, BucketState]]:
        """Return every tracked bucket sorted by key."""
        return sorted(self._states.items())

    def load(self, records: Iterable[Mapping[str, object]]) -> None:
        """Replace all bucket state with ``records``.

        Each record is a mapping with ``key``, ``tokens`` and ``updated_at``.
        Tokens must not exceed the key's burst ceiling and keys must be
        unique.  Nothing changes if any record is malformed.
        """
        states: dict[str, BucketState] = {}
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise TypeError(f"record {index} must be a mapping")
            missing = [f for f in ("key", "tokens", "updated_at") if f not in record]
            if missing:
                raise ValueError(f"record {index} is missing {', '.join(missing)}")
            key = _key(record["key"])
            if key in states:
                raise ValueError(f"record {index} duplicates an earlier key")
            state = BucketState(tokens=record["tokens"], updated_at=record["updated_at"])
            if state.tokens > self.config_for(key).capacity:
                raise ValueError(f"record {index} tokens exceed capacity")
            states[key] = state
        self._states = states

    def reset(self, key: str | None = None) -> None:
        """Forget ``key`` (or every key when ``None``) so it starts full again."""
        if key is None:
            self._states.clear()
        else:
            self._states.pop(_key(key), None)
