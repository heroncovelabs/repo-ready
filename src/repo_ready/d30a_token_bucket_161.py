"""Deterministic multi-key token bucket rate limiter (variant d30a-161).

Each key owns a bucket described by a :class:`BucketConfig`: ``capacity`` is
the burst ceiling (the most tokens the bucket can hold) and ``refill_rate`` is
the number of tokens added per second.  A bucket starts full the first time a
key is seen and refills linearly, never above its capacity.

Nothing here reads a clock: every operation takes ``now`` (seconds, any fixed
epoch) explicitly, so results are fully reproducible.  Time may not move
backwards.  :func:`refill` and :func:`wait_time` are the pure building blocks;
:class:`TokenBucketLimiter` tracks state for many keys, and
:func:`parse_bucket_configs` validates raw configuration records.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_KEY_RE = re.compile(r"[^\s\x00-\x1f\x7f]+")
_RECORD_FIELDS = frozenset({"key", "capacity", "refill_rate"})


class TokenBucketError(ValueError):
    """Raised for invalid configuration, state, keys, costs or timestamps."""


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TokenBucketError(f"{name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise TokenBucketError(f"{name} must be finite, got {value!r}") from None
    if not math.isfinite(number):
        raise TokenBucketError(f"{name} must be finite, got {value!r}")
    return number


def _require_positive(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number <= 0:
        raise TokenBucketError(f"{name} must be > 0, got {value!r}")
    return number


def _require_non_negative(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number < 0:
        raise TokenBucketError(f"{name} must be >= 0, got {value!r}")
    return number


def _require_key(key: object) -> str:
    if not isinstance(key, str):
        raise TokenBucketError(f"key must be a string, got {type(key).__name__}")
    if not _KEY_RE.fullmatch(key):
        raise TokenBucketError(f"key must be non-empty without whitespace or control characters, got {key!r}")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and refill speed (tokens/second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        _require_positive("capacity", self.capacity)
        _require_positive("refill_rate", self.refill_rate)


@dataclass(frozen=True)
class BucketState:
    """Tokens available as of the timestamp ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        _require_non_negative("tokens", self.tokens)
        _require_non_negative("updated_at", self.updated_at)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`TokenBucketLimiter.acquire`.

    ``remaining`` is the token count after the attempt and ``retry_after`` the
    seconds until the same cost would succeed (``0.0`` when allowed).
    """

    key: str
    allowed: bool
    remaining: float
    retry_after: float


def _check_state(config: BucketConfig, state: BucketState, now: object) -> float:
    if state.tokens > config.capacity:
        raise TokenBucketError(f"tokens {state.tokens!r} exceed capacity {config.capacity!r}")
    moment = _require_non_negative("now", now)
    if moment < state.updated_at:
        raise TokenBucketError(f"now {now!r} is earlier than updated_at {state.updated_at!r}")
    return moment


def _check_cost(config: BucketConfig, cost: object) -> float:
    amount = _require_positive("cost", cost)
    if amount > config.capacity:
        raise TokenBucketError(f"cost {cost!r} exceeds capacity {config.capacity!r} and can never be granted")
    return amount


def refill(config: BucketConfig, state: BucketState, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    moment = _check_state(config, state, now)
    tokens = min(config.capacity, state.tokens + (moment - state.updated_at) * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=moment)


def wait_time(config: BucketConfig, state: BucketState, cost: float, now: float) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (``0.0`` if already)."""
    amount = _check_cost(config, cost)
    current = refill(config, state, now)
    return max(0.0, (amount - current.tokens) / config.refill_rate)


def parse_bucket_configs(records: Iterable[Mapping[str, object]]) -> dict[str, BucketConfig]:
    """Validate ``{"key", "capacity", "refill_rate"}`` records into configs.

    The result is ordered by key.  Records must have exactly those fields, and
    duplicate keys are rejected.  An empty iterable yields an empty dict.
    """
    configs: dict[str, BucketConfig] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TokenBucketError(f"record {index} must be a mapping, got {type(record).__name__}")
        fields = set(record)
        if fields != _RECORD_FIELDS:
            missing = sorted(_RECORD_FIELDS - fields)
            extra = sorted(map(repr, fields - _RECORD_FIELDS))
            raise TokenBucketError(f"record {index} has missing fields {missing} and unknown fields {extra}")
        try:
            key = _require_key(record["key"])
            config = BucketConfig(capacity=record["capacity"], refill_rate=record["refill_rate"])
        except TokenBucketError as exc:
            raise TokenBucketError(f"record {index}: {exc}") from None
        if key in configs:
            raise TokenBucketError(f"record {index}: duplicate key {key!r}")
        configs[key] = config
    return dict(sorted(configs.items()))


class TokenBucketLimiter:
    """Token buckets for many keys sharing one monotonic caller-supplied clock.

    Keys listed in ``configs`` use their own config; any other key uses
    ``default`` or is rejected when no default is given.
    """

    def __init__(self, configs: Mapping[str, BucketConfig], default: BucketConfig | None = None) -> None:
        if not isinstance(configs, Mapping):
            raise TokenBucketError(f"configs must be a mapping, got {type(configs).__name__}")
        for key, config in configs.items():
            _require_key(key)
            if not isinstance(config, BucketConfig):
                raise TokenBucketError(f"config for {key!r} must be a BucketConfig")
        if default is not None and not isinstance(default, BucketConfig):
            raise TokenBucketError("default must be a BucketConfig or None")
        self._configs = dict(configs)
        self._default = default
        self._states: dict[str, BucketState] = {}
        self._clock = 0.0

    def _advance(self, now: object) -> float:
        moment = _require_non_negative("now", now)
        if moment < self._clock:
            raise TokenBucketError(f"now {now!r} is earlier than the last timestamp {self._clock!r}")
        self._clock = moment
        return moment

    def config_for(self, key: str) -> BucketConfig:
        """Return the config governing ``key``."""
        _require_key(key)
        config = self._configs.get(key, self._default)
        if config is None:
            raise TokenBucketError(f"unknown key {key!r} and no default config")
        return config

    def _current(self, key: str, now: object, cost: object) -> tuple[BucketConfig, BucketState, float]:
        config = self.config_for(key)
        amount = _check_cost(config, cost)
        moment = self._advance(now)
        state = self._states.get(key, BucketState(tokens=config.capacity, updated_at=moment))
        return config, refill(config, state, moment), amount

    def acquire(self, key: str, now: float, cost: float = 1) -> AcquireResult:
        """Take ``cost`` tokens from ``key`` if available; never partially."""
        config, state, amount = self._current(key, now, cost)
        allowed = state.tokens >= amount
        if allowed:
            state = BucketState(tokens=state.tokens - amount, updated_at=state.updated_at)
        self._states[key] = state
        retry_after = 0.0 if allowed else (amount - state.tokens) / config.refill_rate
        return AcquireResult(key=key, allowed=allowed, remaining=state.tokens, retry_after=retry_after)

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds from ``now`` until ``key`` could grant ``cost`` tokens."""
        config, state, amount = self._current(key, now, cost)
        return max(0.0, (amount - state.tokens) / config.refill_rate)

    def snapshot(self, now: float) -> tuple[tuple[str, float], ...]:
        """Token counts at ``now`` for every key seen so far, sorted by key."""
        moment = self._advance(now)
        return tuple(
            (key, refill(self.config_for(key), state, moment).tokens)
            for key, state in sorted(self._states.items())
        )
