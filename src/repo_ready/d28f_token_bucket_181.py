"""Deterministic multi-key token bucket rate limiter (variant d28f-181).

Each key owns a bucket that holds at most ``capacity`` tokens (the burst
ceiling) and refills continuously at ``refill_rate`` tokens per second.  A
request of ``cost`` tokens is allowed when the bucket holds at least that many
tokens; otherwise it is denied and the decision reports how long the caller
must wait before the same request would succeed.

Time is always supplied by the caller as a number of seconds, so results never
depend on a wall clock and are fully reproducible.  Time must not move
backwards.  All inputs are validated strictly: booleans, non-finite numbers and
empty keys are rejected with ``TypeError`` or ``ValueError``.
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


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value: object, name: str) -> float:
    result = _number(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return result


def _non_negative(value: object, name: str) -> float:
    result = _number(value, name)
    if result < 0:
        raise ValueError(f"{name} must not be negative")
    return result


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("key must be a string")
    if not value.strip():
        raise ValueError("key must not be empty")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity``) and refill speed in tokens per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive(self.capacity, "capacity"))
        object.__setattr__(
            self, "refill_rate", _positive(self.refill_rate, "refill_rate")
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of time ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _non_negative(self.tokens, "tokens"))
        object.__setattr__(self, "updated_at", _number(self.updated_at, "updated_at"))


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt.

    ``retry_after`` is ``0.0`` for allowed requests and otherwise the number of
    seconds until the bucket will hold enough tokens for the same cost.
    """

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    retry_after: float


@dataclass(frozen=True)
class Request:
    """A validated request record for :func:`simulate`."""

    key: str
    at: float
    cost: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", _key(self.key))
        object.__setattr__(self, "at", _number(self.at, "at"))
        object.__setattr__(self, "cost", _positive(self.cost, "cost"))


def refill(config: BucketConfig, state: BucketState, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _number(now, "now")
    elapsed = now - state.updated_at
    if elapsed < 0:
        raise ValueError("now must not be earlier than the last update")
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(
    config: BucketConfig, state: BucketState, now: float, cost: float = 1.0
) -> float:
    """Return seconds from ``now`` until ``cost`` tokens are available.

    Raises ``ValueError`` when ``cost`` exceeds the burst ceiling, because such
    a request can never succeed.
    """
    cost = _positive(cost, "cost")
    if cost > config.capacity:
        raise ValueError("cost must not exceed capacity")
    current = refill(config, state, now)
    deficit = cost - current.tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Token buckets keyed by string, sharing a default configuration.

    ``overrides`` assigns a different configuration to specific keys.  A key's
    bucket is created full the first time it is seen.  Every call takes the
    current time, which must never be earlier than any previously supplied
    time.
    """

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        if overrides is not None and not isinstance(overrides, Mapping):
            raise TypeError("overrides must be a mapping")
        checked: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise TypeError("override values must be BucketConfig")
            checked[_key(key)] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}
        self._clock: float | None = None

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        return self._overrides.get(_key(key), self._default)

    def keys(self) -> list[str]:
        """Return the keys seen so far in sorted order."""
        return sorted(self._states)

    def peek(self, key: str, now: float) -> float:
        """Return the tokens ``key`` would hold at ``now`` without consuming."""
        return self._advance(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Return seconds until ``key`` can afford ``cost`` tokens."""
        state = self._advance(key, now)
        return wait_time(self.config_for(key), state, state.updated_at, cost)

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> Decision:
        """Consume ``cost`` tokens from ``key`` if available and report it."""
        cost = _positive(cost, "cost")
        config = self.config_for(key)
        if cost > config.capacity:
            raise ValueError("cost must not exceed capacity")
        state = self._advance(key, now)
        if state.tokens >= cost:
            state = BucketState(state.tokens - cost, state.updated_at)
            self._states[key] = state
            return Decision(key, state.updated_at, cost, True, state.tokens, 0.0)
        retry = wait_time(config, state, state.updated_at, cost)
        return Decision(key, state.updated_at, cost, False, state.tokens, retry)

    def snapshot(self, now: float) -> list[tuple[str, float]]:
        """Return ``(key, tokens)`` for every known key at ``now``, sorted."""
        now = self._tick(now)
        return [(key, self._advance(key, now).tokens) for key in self.keys()]

    def _tick(self, now: float) -> float:
        now = _number(now, "now")
        if self._clock is not None and now < self._clock:
            raise ValueError("now must not be earlier than a previous call")
        self._clock = now
        return now

    def _advance(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        now = self._tick(now)
        state = self._states.get(key)
        if state is None:
            state = BucketState(config.capacity, now)
        else:
            state = refill(config, state, now)
        self._states[key] = state
        return state


def parse_requests(records: Iterable[object]) -> list[Request]:
    """Validate raw records into :class:`Request` objects.

    Each record must be a mapping with ``key`` and ``at`` and an optional
    ``cost`` (default ``1``), or an existing :class:`Request`.  Errors name the
    zero-based index of the malformed record.
    """
    requests: list[Request] = []
    for index, record in enumerate(records):
        if isinstance(record, Request):
            requests.append(record)
            continue
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        missing = [field for field in ("key", "at") if field not in record]
        if missing:
            raise ValueError(f"record {index} is missing {', '.join(missing)}")
        if set(record) - {"key", "at", "cost"}:
            raise ValueError(f"record {index} has unknown fields")
        try:
            requests.append(
                Request(record["key"], record["at"], record.get("cost", 1.0))
            )
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return requests


def simulate(
    default: BucketConfig,
    records: Iterable[object],
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Replay ``records`` through a fresh limiter and return each decision.

    Records are processed in time order; records with equal times keep their
    input order, so the result is deterministic for any input ordering.
    """
    limiter = TokenBucketLimiter(default, overrides)
    requests = sorted(parse_requests(records), key=lambda request: request.at)
    return [
        limiter.try_acquire(request.key, request.at, request.cost)
        for request in requests
    ]
