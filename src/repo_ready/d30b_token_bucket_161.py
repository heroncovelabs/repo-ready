"""Deterministic multi-key token bucket rate limiter (variant d30b-161).

Time is never read from a clock: every operation takes an explicit ``now``
timestamp in seconds, so results are fully reproducible. Each key owns a
bucket that starts full, refills linearly at ``refill_rate`` tokens per second
and never holds more than ``capacity`` tokens (the burst ceiling).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BucketConfig",
    "BucketState",
    "TokenBucketLimiter",
    "parse_bucket_records",
    "refill",
    "wait_time",
]

_RECORD_FIELDS = frozenset({"key", "capacity", "refill_rate"})


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_positive(name: str, value: object) -> float:
    number = _check_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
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
        object.__setattr__(self, "capacity", _check_positive("capacity", self.capacity))
        object.__setattr__(self, "refill_rate", _check_positive("refill_rate", self.refill_rate))


@dataclass(frozen=True)
class BucketState:
    """Token count of a bucket as of timestamp ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        tokens = _check_number("tokens", self.tokens)
        if tokens < 0:
            raise ValueError(f"tokens must be >= 0, got {self.tokens!r}")
        object.__setattr__(self, "tokens", tokens)
        object.__setattr__(self, "updated_at", _check_number("updated_at", self.updated_at))


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _check_number("now", now)
    if now < state.updated_at:
        raise ValueError(f"now ({now}) is earlier than last update ({state.updated_at})")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def _check_cost(cost: object, config: BucketConfig) -> float:
    cost = _check_positive("cost", cost)
    if cost > config.capacity:
        raise ValueError(f"cost ({cost}) exceeds bucket capacity ({config.capacity})")
    return cost


def wait_time(state: BucketState, config: BucketConfig, cost: float = 1) -> float:
    """Seconds after ``state.updated_at`` until ``cost`` tokens are available."""
    cost = _check_cost(cost, config)
    deficit = cost - state.tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


def parse_bucket_records(records: Iterable[Mapping[str, object]]) -> dict[str, BucketConfig]:
    """Build per-key configs from records with ``key``, ``capacity`` and ``refill_rate``.

    The result is ordered by key. Malformed records and duplicate keys raise.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    configs: dict[str, BucketConfig] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        fields = set(record)
        missing = sorted(_RECORD_FIELDS - fields, key=str)
        unknown = sorted(fields - _RECORD_FIELDS, key=str)
        if missing:
            raise ValueError(f"record {index} is missing fields: {', '.join(missing)}")
        if unknown:
            raise ValueError(f"record {index} has unknown fields: {', '.join(map(str, unknown))}")
        key = _check_key(record["key"])
        if key in configs:
            raise ValueError(f"record {index} duplicates key {key!r}")
        configs[key] = BucketConfig(capacity=record["capacity"], refill_rate=record["refill_rate"])
    return dict(sorted(configs.items()))


class TokenBucketLimiter:
    """Independent token buckets per key sharing a default config.

    ``overrides`` assigns a dedicated config to specific keys. Timestamps passed
    for one key must never go backwards.
    """

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        if overrides is not None and not isinstance(overrides, Mapping):
            raise TypeError("overrides must be a mapping of key to BucketConfig")
        self._default = default
        self._overrides: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig")
            self._overrides[_check_key(key)] = config
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Config that governs ``key``."""
        return self._overrides.get(_check_key(key), self._default)

    def _state_at(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=_check_number("now", now))
        return refill(state, config, now)

    def available(self, key: str, now: float) -> float:
        """Tokens available to ``key`` at ``now`` (does not consume)."""
        return self._state_at(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds from ``now`` until ``key`` can spend ``cost`` tokens."""
        return wait_time(self._state_at(key, now), self.config_for(key), cost)

    def try_acquire(self, key: str, now: float, cost: float = 1) -> bool:
        """Spend ``cost`` tokens for ``key`` if available; return whether it succeeded."""
        config = self.config_for(key)
        cost = _check_cost(cost, config)
        state = self._state_at(key, now)
        if state.tokens < cost:
            self._states[key] = state
            return False
        self._states[key] = BucketState(tokens=state.tokens - cost, updated_at=state.updated_at)
        return True

    def keys(self) -> list[str]:
        """Keys that have been touched by ``try_acquire``, sorted."""
        return sorted(self._states)

    def snapshot(self, now: float) -> list[tuple[str, float]]:
        """``(key, available tokens)`` at ``now`` for every tracked key, sorted by key."""
        return [(key, self.available(key, now)) for key in self.keys()]
