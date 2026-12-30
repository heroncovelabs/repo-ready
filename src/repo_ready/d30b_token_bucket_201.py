"""Deterministic multi-key token bucket rate limiter (variant d30b-201).

Each key owns a bucket holding at most ``capacity`` tokens (the burst
ceiling). Tokens refill continuously at ``refill_rate`` tokens per second.
Time is always supplied by the caller, so every result is reproducible.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Mapping

__all__ = [
    "BucketConfig",
    "BucketState",
    "Decision",
    "TokenBucketLimiter",
    "parse_configs",
    "refill",
    "wait_time",
]

_KEY_RE = re.compile(r"[A-Za-z0-9_.:-]+")
_RECORD_FIELDS = frozenset({"key", "capacity", "refill_rate"})


def _number(name: str, value: object, *, allow_zero: bool = False) -> float:
    """Return ``value`` as a finite float, rejecting bools and negatives."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0 or (number == 0 and not allow_zero):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
    return number


def _timestamp(name: str, value: object) -> float:
    return _number(name, value, allow_zero=True)


def _validate_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not _KEY_RE.fullmatch(key):
        raise ValueError(f"key must match {_KEY_RE.pattern}, got {key!r}")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity``) and refill speed in tokens per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _number("capacity", self.capacity))
        object.__setattr__(
            self, "refill_rate", _number("refill_rate", self.refill_rate)
        )


@dataclass(frozen=True)
class BucketState:
    """Token count observed at time ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "tokens", _number("tokens", self.tokens, allow_zero=True)
        )
        object.__setattr__(
            self, "updated_at", _timestamp("updated_at", self.updated_at)
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of an acquire attempt."""

    allowed: bool
    remaining: float
    retry_after: float


def _validate_cost(config: BucketConfig, cost: object) -> float:
    amount = _number("cost", cost)
    if amount > config.capacity:
        raise ValueError(
            f"cost {amount!r} exceeds burst ceiling {config.capacity!r}"
        )
    return amount


def refill(config: BucketConfig, state: BucketState, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    moment = _timestamp("now", now)
    if moment < state.updated_at:
        raise ValueError(
            f"now {moment!r} is earlier than last update {state.updated_at!r}"
        )
    if state.tokens > config.capacity:
        raise ValueError(
            f"tokens {state.tokens!r} exceed capacity {config.capacity!r}"
        )
    elapsed = moment - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=moment)


def wait_time(
    config: BucketConfig, state: BucketState, now: float, cost: float = 1
) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (0 if ready)."""
    amount = _validate_cost(config, cost)
    current = refill(config, state, now)
    deficit = amount - current.tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


def parse_configs(records: Iterable[Mapping[str, object]]) -> dict[str, BucketConfig]:
    """Build per-key configs from records with ``key``/``capacity``/``refill_rate``.

    Records must contain exactly those fields; duplicate keys are rejected.
    The result is ordered by key.
    """
    configs: dict[str, BucketConfig] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        fields = set(record)
        missing = sorted(_RECORD_FIELDS - fields, key=str)
        unknown = sorted(fields - _RECORD_FIELDS, key=str)
        if missing or unknown:
            raise ValueError(
                f"record {index} has missing fields {missing} "
                f"and unknown fields {unknown}"
            )
        key = _validate_key(record["key"])
        if key in configs:
            raise ValueError(f"record {index} duplicates key {key!r}")
        configs[key] = BucketConfig(
            capacity=record["capacity"],  # type: ignore[arg-type]
            refill_rate=record["refill_rate"],  # type: ignore[arg-type]
        )
    return dict(sorted(configs.items()))


class TokenBucketLimiter:
    """Independent token buckets keyed by string.

    A key's bucket starts full the first time it is seen. Keys without an
    explicit config use ``default``; if there is no default they are rejected.
    """

    def __init__(
        self,
        default: BucketConfig | None = None,
        configs: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if default is not None and not isinstance(default, BucketConfig):
            raise TypeError("default must be a BucketConfig or None")
        self._default = default
        self._configs: dict[str, BucketConfig] = {}
        for key, config in (configs or {}).items():
            if not isinstance(config, BucketConfig):
                raise TypeError(f"config for {key!r} must be a BucketConfig")
            self._configs[_validate_key(key)] = config
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the config governing ``key``."""
        _validate_key(key)
        config = self._configs.get(key, self._default)
        if config is None:
            raise KeyError(f"no config for key {key!r} and no default")
        return config

    def _current(self, key: str, now: float) -> tuple[BucketConfig, BucketState]:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            state = BucketState(
                tokens=config.capacity, updated_at=_timestamp("now", now)
            )
        return config, refill(config, state, now)

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Consume ``cost`` tokens for ``key`` if available at ``now``."""
        config, state = self._current(key, now)
        amount = _validate_cost(config, cost)
        if state.tokens >= amount:
            state = BucketState(tokens=state.tokens - amount, updated_at=now)
            self._states[key] = state
            return Decision(allowed=True, remaining=state.tokens, retry_after=0.0)
        self._states[key] = state
        retry_after = (amount - state.tokens) / config.refill_rate
        return Decision(allowed=False, remaining=state.tokens, retry_after=retry_after)

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds until ``cost`` tokens are available for ``key``; no mutation."""
        config, state = self._current(key, now)
        return wait_time(config, state, now, cost)

    def snapshot(self, now: float) -> tuple[tuple[str, float], ...]:
        """Token counts of all tracked keys at ``now``, sorted by key."""
        result = []
        for key in sorted(self._states):
            config = self.config_for(key)
            result.append((key, refill(config, self._states[key], now).tokens))
        return tuple(result)
