"""Deterministic multi-key token bucket rate limiter (variant d30a-181).

Each key owns a bucket holding at most ``capacity`` tokens (the burst
ceiling).  Tokens refill continuously at ``refill_rate`` tokens per second
and a request of ``cost`` tokens is allowed only when the bucket holds at
least that many.  A denied request consumes nothing and reports how many
seconds the caller must wait before the same request would succeed.

Time is never read from the system clock: every operation takes an explicit
``now`` timestamp in seconds, so results are fully reproducible.  Timestamps
must never move backwards.  A key seen for the first time starts with a full
bucket.

Invalid input raises ``TypeError`` (wrong type) or ``ValueError`` (right type,
unacceptable value).  Booleans, NaN and infinities are never accepted as
numbers.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_KEY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}")
_RECORD_FIELDS = frozenset({"key", "at", "cost"})


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate shared by every bucket of a limiter."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        _require_positive("capacity", self.capacity)
        _require_positive("refill_rate", self.refill_rate)


@dataclass(frozen=True)
class BucketState:
    """Tokens held by one bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        _require_time("tokens", self.tokens)
        _require_time("updated_at", self.updated_at)


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt."""

    key: str
    at: float
    cost: float
    allowed: bool
    remaining: float
    wait_seconds: float


@dataclass(frozen=True)
class Request:
    """A validated request record: ``cost`` tokens for ``key`` at ``at``."""

    key: str
    at: float
    cost: float = 1

    def __post_init__(self) -> None:
        _require_key(self.key)
        _require_time("at", self.at)
        _require_positive("cost", self.cost)


def refill(config: BucketConfig, state: BucketState, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    _require_config(config)
    if not isinstance(state, BucketState):
        raise TypeError("state must be a BucketState")
    _require_time("now", now)
    if now < state.updated_at:
        raise ValueError("now must not be earlier than the bucket's last update")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(config: BucketConfig, tokens: float, cost: float) -> float:
    """Return seconds until a bucket holding ``tokens`` can pay ``cost``."""
    _require_config(config)
    _require_number("tokens", tokens)
    if tokens < 0 or tokens > config.capacity:
        raise ValueError("tokens must be between 0 and capacity")
    _require_cost(config, cost)
    if tokens >= cost:
        return 0.0
    return (cost - tokens) / config.refill_rate


class TokenBucketLimiter:
    """Token bucket rate limiter keeping one independent bucket per key."""

    def __init__(self, config: BucketConfig) -> None:
        _require_config(config)
        self._config = config
        self._buckets: dict[str, BucketState] = {}
        self._clock = 0.0

    @property
    def config(self) -> BucketConfig:
        return self._config

    def acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Try to take ``cost`` tokens from ``key``'s bucket at ``now``."""
        _require_key(key)
        _require_cost(self._config, cost)
        state = self._advance(key, now)
        allowed = state.tokens >= cost
        if allowed:
            state = BucketState(tokens=state.tokens - cost, updated_at=now)
        self._buckets[key] = state
        wait = 0.0 if allowed else wait_time(self._config, state.tokens, cost)
        return Decision(
            key=key,
            at=now,
            cost=cost,
            allowed=allowed,
            remaining=state.tokens,
            wait_seconds=wait,
        )

    def peek(self, key: str, now: float) -> float:
        """Return the tokens ``key`` would hold at ``now`` without consuming."""
        _require_key(key)
        return self._advance(key, now).tokens

    def snapshot(self, now: float) -> tuple[tuple[str, float], ...]:
        """Return ``(key, tokens)`` for every known key at ``now``, sorted by key."""
        self._check_clock(now)
        return tuple(
            (key, refill(self._config, self._buckets[key], now).tokens)
            for key in sorted(self._buckets)
        )

    def reset(self, key: str) -> None:
        """Forget ``key`` so its next request starts with a full bucket."""
        _require_key(key)
        self._buckets.pop(key, None)

    def _advance(self, key: str, now: float) -> BucketState:
        self._check_clock(now)
        self._clock = now
        state = self._buckets.get(key)
        if state is None:
            return BucketState(tokens=self._config.capacity, updated_at=now)
        return refill(self._config, state, now)

    def _check_clock(self, now: float) -> None:
        _require_time("now", now)
        if now < self._clock:
            raise ValueError("now must not be earlier than a previous timestamp")


def parse_requests(records: Iterable[Mapping[str, object]]) -> list[Request]:
    """Validate request records and return them ordered by time.

    Each record is a mapping with ``key`` (str), ``at`` (seconds) and an
    optional ``cost`` (default 1).  Unknown fields are rejected.  Records
    sharing a timestamp keep their input order.  Errors name the record index.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    requests: list[Request] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        unknown = set(record) - _RECORD_FIELDS
        if unknown:
            raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
        for name in ("key", "at"):
            if name not in record:
                raise ValueError(f"record {index} is missing {name!r}")
        try:
            request = Request(
                key=record["key"], at=record["at"], cost=record.get("cost", 1)
            )
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
        requests.append(request)
    return sorted(requests, key=lambda request: request.at)


def simulate(
    config: BucketConfig, records: Iterable[Mapping[str, object]]
) -> list[Decision]:
    """Run ``records`` through a fresh limiter and return each decision in time order."""
    requests = parse_requests(records)
    limiter = TokenBucketLimiter(config)
    return [limiter.acquire(r.key, r.at, r.cost) for r in requests]


def _require_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _require_positive(name: str, value: object) -> None:
    _require_number(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0")


def _require_time(name: str, value: object) -> None:
    _require_number(name, value)
    if value < 0:
        raise ValueError(f"{name} must not be negative")


def _require_cost(config: BucketConfig, cost: object) -> None:
    _require_positive("cost", cost)
    if cost > config.capacity:
        raise ValueError("cost must not exceed capacity")


def _require_config(config: object) -> None:
    if not isinstance(config, BucketConfig):
        raise TypeError("config must be a BucketConfig")


def _require_key(key: object) -> None:
    if not isinstance(key, str):
        raise TypeError("key must be a string")
    if not _KEY_RE.fullmatch(key):
        raise ValueError(
            "key must be 1-128 characters of letters, digits, '_', '.', ':', '/', '-'"
            " starting with a letter or digit"
        )
