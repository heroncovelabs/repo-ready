"""Deterministic multi-key token bucket rate limiter (variant d30a-101).

Every bucket holds at most ``capacity`` tokens (the burst ceiling) and gains
``refill_rate`` tokens per second. Time is never read from a clock: callers
pass ``now`` explicitly, so identical inputs always yield identical results.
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
    "process_requests",
    "refill",
    "wait_time",
]

_RECORD_FIELDS = frozenset({"key", "at", "cost"})


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _require_positive(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be greater than 0, got {value!r}")
    return number


def _require_non_negative(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return number


def _require_key(value: object) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"key must be a non-empty string without surrounding whitespace, got {value!r}")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and ``refill_rate`` tokens per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _require_positive("capacity", self.capacity))
        object.__setattr__(self, "refill_rate", _require_positive("refill_rate", self.refill_rate))


@dataclass(frozen=True)
class BucketState:
    """Tokens available as of timestamp ``updated_at`` (seconds)."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _require_non_negative("tokens", self.tokens))
        object.__setattr__(self, "updated_at", _require_non_negative("updated_at", self.updated_at))


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquisition attempt; ``retry_after`` is 0.0 when allowed."""

    key: str
    at: float
    cost: float
    allowed: bool
    remaining: float
    retry_after: float


def refill(config: BucketConfig, state: BucketState, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _require_non_negative("now", now)
    if now < state.updated_at:
        raise ValueError(f"now ({now!r}) is earlier than last update ({state.updated_at!r})")
    if state.tokens > config.capacity:
        raise ValueError(f"tokens ({state.tokens!r}) exceed capacity ({config.capacity!r})")
    gained = (now - state.updated_at) * config.refill_rate
    return BucketState(tokens=min(config.capacity, state.tokens + gained), updated_at=now)


def wait_time(config: BucketConfig, state: BucketState, now: float, cost: float = 1) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (0.0 if already)."""
    cost = _require_positive("cost", cost)
    if cost > config.capacity:
        raise ValueError(f"cost ({cost!r}) exceeds capacity ({config.capacity!r}) and can never be met")
    current = refill(config, state, now)
    if current.tokens >= cost:
        return 0.0
    return (cost - current.tokens) / config.refill_rate


class TokenBucketLimiter:
    """Independent buckets per key; unseen keys start full at their first request."""

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise ValueError(f"default must be a BucketConfig, got {default!r}")
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, Mapping):
            raise ValueError(f"overrides must be a mapping, got {overrides!r}")
        checked: dict[str, BucketConfig] = {}
        for key, config in overrides.items():
            _require_key(key)
            if not isinstance(config, BucketConfig):
                raise ValueError(f"override for {key!r} must be a BucketConfig, got {config!r}")
            checked[key] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        return self._overrides.get(_require_key(key), self._default)

    def _current(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=_require_non_negative("now", now))
        return refill(config, state, now)

    def available(self, key: str, now: float) -> float:
        """Tokens ``key`` could spend at ``now``, without changing state."""
        return self._current(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds ``key`` must wait from ``now`` before ``cost`` tokens are free."""
        return wait_time(self.config_for(key), self._current(key, now), now, cost)

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Spend ``cost`` tokens if available; denied requests consume nothing."""
        cost = _require_positive("cost", cost)
        config = self.config_for(key)
        current = self._current(key, now)
        retry_after = wait_time(config, current, current.updated_at, cost)
        allowed = retry_after == 0.0
        if allowed:
            current = BucketState(tokens=current.tokens - cost, updated_at=current.updated_at)
        self._states[key] = current
        return Decision(
            key=key,
            at=current.updated_at,
            cost=cost,
            allowed=allowed,
            remaining=current.tokens,
            retry_after=retry_after,
        )

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """Stored bucket states, sorted by key."""
        return tuple(sorted(self._states.items()))


def _parse_record(limiter: TokenBucketLimiter, index: int, record: object) -> tuple[str, float, float]:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {record!r}")
    unknown = set(record) - _RECORD_FIELDS
    if unknown:
        raise ValueError(f"record {index} has unknown fields: {sorted(map(repr, unknown))}")
    for field in ("key", "at"):
        if field not in record:
            raise ValueError(f"record {index} is missing {field!r}")
    try:
        key = _require_key(record["key"])
        at = _require_non_negative("at", record["at"])
        cost = _require_positive("cost", record.get("cost", 1))
        capacity = limiter.config_for(key).capacity
        if cost > capacity:
            raise ValueError(f"cost ({cost!r}) exceeds capacity ({capacity!r}) and can never be met")
    except ValueError as exc:
        raise ValueError(f"record {index}: {exc}") from None
    return key, at, cost


def process_requests(
    limiter: TokenBucketLimiter,
    records: Iterable[Mapping[str, object]],
) -> list[Decision]:
    """Validate all ``{"key", "at", "cost"?}`` records, then apply them in order.

    Records are processed by ascending ``at``; ties keep their input order.
    Nothing is applied if any record is malformed.
    """
    parsed = [_parse_record(limiter, index, record) for index, record in enumerate(records)]
    ordered = sorted(parsed, key=lambda item: item[1])
    return [limiter.try_acquire(key, at, cost) for key, at, cost in ordered]
