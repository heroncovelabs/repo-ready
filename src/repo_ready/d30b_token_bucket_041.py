"""Deterministic multi-key token bucket rate limiter (variant d30b-041).

Time is always supplied by the caller (seconds as a float), so every result is
reproducible. Each key owns an independent bucket that starts full, refills at
``refill_rate`` tokens per second and never holds more than ``capacity``
tokens (the burst ceiling).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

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

_KEY_RE = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_RECORD_FIELDS = frozenset({"key", "at", "cost"})


def _number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(name: str, value: Any) -> float:
    number = _number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return number


def _non_negative(name: str, value: Any) -> float:
    number = _number(name, value)
    if number < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return number


def _validate_key(key: Any) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not _KEY_RE.fullmatch(key):
        raise ValueError(f"key must match {_KEY_RE.pattern}, got {key!r}")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and refill speed (tokens/second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive("capacity", self.capacity))
        object.__setattr__(
            self, "refill_rate", _positive("refill_rate", self.refill_rate)
        )

    def validate_cost(self, cost: Any) -> float:
        """Return ``cost`` as a float, refusing costs no bucket could ever pay."""
        value = _positive("cost", cost)
        if value > self.capacity:
            raise ValueError(
                f"cost {value!r} exceeds bucket capacity {self.capacity!r}"
            )
        return value


@dataclass(frozen=True)
class BucketState:
    """Tokens available as of ``updated_at`` (seconds)."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _non_negative("tokens", self.tokens))
        object.__setattr__(
            self, "updated_at", _non_negative("updated_at", self.updated_at)
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt."""

    key: str
    allowed: bool
    tokens_remaining: float
    retry_after: float


@dataclass(frozen=True)
class Request:
    """One validated acquire request."""

    key: str
    at: float
    cost: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", _validate_key(self.key))
        object.__setattr__(self, "at", _non_negative("at", self.at))
        object.__setattr__(self, "cost", _positive("cost", self.cost))


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _non_negative("now", now)
    if now < state.updated_at:
        raise ValueError(
            f"now {now!r} is earlier than last update {state.updated_at!r}"
        )
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(
    state: BucketState, config: BucketConfig, now: float, cost: float = 1.0
) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (0.0 if already)."""
    cost = config.validate_cost(cost)
    current = refill(state, config, now)
    deficit = cost - current.tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Independent token buckets per key, with optional per-key configs."""

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        checked: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig")
            checked[_validate_key(key)] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the config governing ``key``."""
        return self._overrides.get(_validate_key(key), self._default)

    def _current(self, key: str, now: float) -> tuple[BucketConfig, BucketState]:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            state = BucketState(tokens=config.capacity, updated_at=now)
        return config, refill(state, config, now)

    def peek(self, key: str, now: float) -> float:
        """Tokens ``key`` would hold at ``now``, without changing any state."""
        return self._current(key, now)[1].tokens

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Seconds from ``now`` until ``key`` can pay ``cost``."""
        config, state = self._current(key, now)
        return wait_time(state, config, state.updated_at, cost)

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> Decision:
        """Spend ``cost`` tokens from ``key`` if available; never blocks."""
        config, state = self._current(key, now)
        cost = config.validate_cost(cost)
        if state.tokens >= cost:
            state = BucketState(state.tokens - cost, state.updated_at)
            self._states[key] = state
            return Decision(key, True, state.tokens, 0.0)
        self._states[key] = state
        retry = wait_time(state, config, state.updated_at, cost)
        return Decision(key, False, state.tokens, retry)

    def snapshot(self) -> list[tuple[str, BucketState]]:
        """Known bucket states sorted by key."""
        return sorted(self._states.items())


def parse_requests(records: Iterable[Mapping[str, Any]]) -> list[Request]:
    """Validate raw records (``key``, ``at`` and optional ``cost``) into requests."""
    requests: list[Request] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        unknown = sorted(map(str, set(record) - _RECORD_FIELDS))
        if unknown:
            raise ValueError(f"record {index} has unknown fields {unknown}")
        missing = sorted({"key", "at"} - set(record))
        if missing:
            raise ValueError(f"record {index} is missing fields {missing}")
        try:
            request = Request(record["key"], record["at"], record.get("cost", 1.0))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
        requests.append(request)
    return requests


def simulate(
    default: BucketConfig,
    requests: Iterable[Request],
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Replay ``requests`` in time order (ties keep input order) on a fresh limiter."""
    limiter = TokenBucketLimiter(default, overrides)
    pending = list(requests)
    if not all(isinstance(request, Request) for request in pending):
        raise TypeError("requests must contain Request instances")
    ordered = sorted(pending, key=lambda request: request.at)
    return [limiter.try_acquire(r.key, r.at, r.cost) for r in ordered]
