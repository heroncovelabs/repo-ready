"""Deterministic multi-key token bucket rate limiter (variant d28f-211).

Pure standard library.  Each key owns a bucket that holds at most
``capacity`` tokens (the burst ceiling) and regains ``refill_rate`` tokens
per second, never exceeding the ceiling.  A fresh bucket starts full.

Time is never read from a clock: every call takes an explicit ``now`` in
seconds, so results are reproducible.  Time must not move backwards for a
key; doing so raises :class:`ValueError`.

:func:`simulate` replays request records, mappings with:

- ``key``: non-empty bucket name, required;
- ``at``: request time in seconds, required;
- ``cost``: tokens requested, optional, defaults to ``1``.

Records are processed in ``at`` order, ties keeping their input order, so
the decisions are deterministic.  Malformed records raise
:class:`ValueError` naming the offending record index.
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


def _number(value: object, field: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if value < 0 or (value == 0 and not allow_zero):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field} must be {bound}, got {value!r}")
    return float(value)


def _check_key(key: object) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"key must be a non-empty string, got {key!r}")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling ``capacity`` and ``refill_rate`` in tokens per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        _number(self.capacity, "capacity", allow_zero=False)
        _number(self.refill_rate, "refill_rate", allow_zero=False)


@dataclass(frozen=True)
class BucketState:
    """Tokens available in a bucket as of time ``updated_at``."""

    tokens: float
    updated_at: float


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt against the bucket for ``key``."""

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _number(now, "now", allow_zero=True)
    if now < state.updated_at:
        raise ValueError(f"now {now!r} is before last update {state.updated_at!r}")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def _check_cost(cost: object, config: BucketConfig) -> float:
    cost = _number(cost, "cost", allow_zero=False)
    if cost > config.capacity:
        raise ValueError(f"cost {cost!r} exceeds capacity {config.capacity!r}")
    return cost


def wait_time(state: BucketState, config: BucketConfig, cost: float, now: float) -> float:
    """Return seconds from ``now`` until ``cost`` tokens are available.

    Raises :class:`ValueError` when ``cost`` exceeds the burst ceiling, since
    such a request could never succeed.
    """
    cost = _check_cost(cost, config)
    current = refill(state, config, now)
    deficit = cost - current.tokens
    return deficit / config.refill_rate if deficit > 0 else 0.0


class TokenBucketLimiter:
    """Token buckets keyed by name, sharing a default :class:`BucketConfig`.

    ``overrides`` assigns a specific config to individual keys.
    """

    def __init__(
        self,
        config: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(config, BucketConfig):
            raise ValueError(f"config must be a BucketConfig, got {config!r}")
        overrides = dict(overrides or {})
        for key, override in overrides.items():
            _check_key(key)
            if not isinstance(override, BucketConfig):
                raise ValueError(f"override for {key!r} must be a BucketConfig")
        self._default = config
        self._overrides = overrides
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the config governing ``key``."""
        return self._overrides.get(_check_key(key), self._default)

    def state(self, key: str, now: float) -> BucketState:
        """Return the state of ``key`` at ``now`` without consuming tokens."""
        config = self.config_for(key)
        current = self._states.get(key)
        if current is None:
            now = _number(now, "now", allow_zero=True)
            return BucketState(tokens=config.capacity, updated_at=now)
        return refill(current, config, now)

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Return seconds until ``key`` could afford ``cost`` tokens."""
        config = self.config_for(key)
        return wait_time(self.state(key, now), config, cost, now)

    def acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Consume ``cost`` tokens from ``key`` at ``now`` if available.

        A denied request consumes nothing and reports the wait until it
        would succeed.
        """
        config = self.config_for(key)
        cost = _check_cost(cost, config)
        current = self.state(key, now)
        wait = wait_time(current, config, cost, current.updated_at)
        allowed = wait == 0.0
        if allowed:
            current = BucketState(current.tokens - cost, current.updated_at)
        self._states[key] = current
        return Decision(
            key=key,
            at=current.updated_at,
            cost=cost,
            allowed=allowed,
            tokens_remaining=current.tokens,
            wait_seconds=wait,
        )

    def keys(self) -> list[str]:
        """Return the keys seen so far, sorted."""
        return sorted(self._states)


def _record(index: int, record: object) -> tuple[float, int, str, float]:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {record!r}")
    try:
        key = _check_key(record.get("key"))
        at = _number(record.get("at"), "at", allow_zero=True)
        cost = _number(record.get("cost", 1), "cost", allow_zero=False)
    except ValueError as exc:
        raise ValueError(f"record {index}: {exc}") from None
    return at, index, key, cost


def simulate(
    records: Iterable[Mapping[str, object]],
    config: BucketConfig,
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Replay ``records`` through a fresh limiter in time order.

    Returns one :class:`Decision` per record; an empty input yields ``[]``.
    """
    limiter = TokenBucketLimiter(config, overrides)
    parsed = sorted(_record(index, record) for index, record in enumerate(records))
    return [limiter.acquire(key, at, cost) for at, _, key, cost in parsed]
