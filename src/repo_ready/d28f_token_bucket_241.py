"""Deterministic multi-key token bucket rate limiter (variant d28f-241).

Each key owns a bucket holding at most ``capacity`` tokens (the burst
ceiling).  Tokens refill continuously at ``refill_rate`` tokens per second and
never exceed the ceiling.  A request of ``cost`` tokens is allowed when the
bucket holds at least ``cost`` tokens; otherwise it is denied and the decision
reports how many seconds to wait until it would succeed.

Time is always passed in explicitly (seconds as a finite, non-negative
number), so identical inputs yield identical decisions.  Buckets for new keys
start full.  Every public entry point validates its arguments strictly and
raises ``TypeError`` or ``ValueError`` on malformed input.  Only the standard
library is used.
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


def _require_number(name: str, value: object, *, positive: bool) -> float:
    """Return ``value`` as a float after checking it is a finite real number.

    With ``positive`` the value must be strictly greater than zero, otherwise
    it must be non-negative.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and number <= 0:
        raise ValueError(f"{name} must be greater than zero, got {value!r}")
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return number


def _require_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a string, got {type(key).__name__}")
    if not key:
        raise ValueError("key must not be empty")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and ``refill_rate`` in tokens per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _require_number("capacity", self.capacity, positive=True))
        object.__setattr__(
            self, "refill_rate", _require_number("refill_rate", self.refill_rate, positive=True)
        )


@dataclass(frozen=True)
class BucketState:
    """Token count of one bucket as of time ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _require_number("tokens", self.tokens, positive=False))
        object.__setattr__(
            self, "updated_at", _require_number("updated_at", self.updated_at, positive=False)
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt.

    ``remaining`` is the token count after the attempt and ``retry_after`` the
    seconds to wait before the same request would succeed (``0.0`` if allowed).
    """

    key: str
    cost: float
    at: float
    allowed: bool
    remaining: float
    retry_after: float


def _require_cost(config: BucketConfig, cost: object) -> float:
    number = _require_number("cost", cost, positive=True)
    if number > config.capacity:
        raise ValueError(f"cost ({cost!r}) exceeds bucket capacity ({config.capacity!r})")
    return number


def refill(config: BucketConfig, state: BucketState, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling.

    Raises ``ValueError`` when ``now`` precedes ``state.updated_at``.
    """
    now = _require_number("now", now, positive=False)
    if now < state.updated_at:
        raise ValueError(f"now ({now!r}) is earlier than updated_at ({state.updated_at!r})")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(config: BucketConfig, state: BucketState, cost: float, now: float) -> float:
    """Return seconds from ``now`` until ``state`` holds at least ``cost`` tokens.

    Raises ``ValueError`` when ``cost`` exceeds the burst ceiling, since such a
    request can never succeed.
    """
    cost = _require_cost(config, cost)
    current = refill(config, state, now)
    deficit = cost - current.tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Token buckets keyed by string, sharing one monotonic clock.

    ``overrides`` assigns per-key configurations; every other key uses
    ``default``.  Calls must not move time backwards.
    """

    def __init__(
        self, default: BucketConfig, overrides: Mapping[str, BucketConfig] | None = None
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        checked: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig")
            checked[_require_key(key)] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}
        self._clock = 0.0

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        return self._overrides.get(_require_key(key), self._default)

    def _advance(self, key: str, now: float, cost: float) -> tuple[BucketConfig, BucketState]:
        """Validate a request, then refill ``key``'s bucket up to ``now``."""
        config = self.config_for(key)
        _require_cost(config, cost)
        now = _require_number("now", now, positive=False)
        if now < self._clock:
            raise ValueError(f"now ({now!r}) is earlier than the last call ({self._clock!r})")
        self._clock = now
        state = self._states.get(key, BucketState(tokens=config.capacity, updated_at=now))
        state = refill(config, state, now)
        self._states[key] = state
        return config, state

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Take ``cost`` tokens from ``key``'s bucket at ``now`` if available."""
        config, state = self._advance(key, now, cost)
        retry_after = wait_time(config, state, cost, state.updated_at)
        allowed = retry_after == 0.0
        if allowed:
            state = BucketState(tokens=state.tokens - cost, updated_at=state.updated_at)
            self._states[key] = state
        return Decision(
            key=key,
            cost=float(cost),
            at=state.updated_at,
            allowed=allowed,
            remaining=state.tokens,
            retry_after=retry_after,
        )

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Return seconds from ``now`` until ``key`` could afford ``cost`` tokens."""
        config, state = self._advance(key, now, cost)
        return wait_time(config, state, cost, state.updated_at)

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """Return every tracked bucket's last stored state, sorted by key."""
        return tuple(sorted(self._states.items()))


def _parse_record(index: int, record: object) -> tuple[float, str, float]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
    unknown = set(record) - {"key", "at", "cost"}
    if unknown:
        raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
    for field in ("key", "at"):
        if field not in record:
            raise ValueError(f"record {index} is missing {field!r}")
    try:
        key = _require_key(record["key"])
        at = _require_number("at", record["at"], positive=False)
        cost = _require_number("cost", record.get("cost", 1), positive=True)
    except (TypeError, ValueError) as error:
        raise type(error)(f"record {index}: {error}") from None
    return at, key, cost


def simulate(
    default: BucketConfig,
    records: Iterable[Mapping[str, object]],
    overrides: Mapping[str, BucketConfig] | None = None,
) -> tuple[Decision, ...]:
    """Replay request ``records`` through a fresh limiter and return the decisions.

    Each record is a mapping with ``key`` (non-empty string), ``at`` (seconds)
    and an optional ``cost`` (default ``1``).  All records are validated before
    any is processed.  Records run in order of ``at``; ties keep input order.
    """
    parsed = [_parse_record(index, record) for index, record in enumerate(records)]
    limiter = TokenBucketLimiter(default, overrides)
    ordered = sorted(enumerate(parsed), key=lambda item: (item[1][0], item[0]))
    return tuple(limiter.try_acquire(key, at, cost) for _, (at, key, cost) in ordered)
