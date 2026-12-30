"""Deterministic multi-key token bucket rate limiter (variant d30b-111).

Pure standard library.  Each key owns a bucket configured by a
:class:`BucketConfig`:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_tokens`` tokens are added every ``refill_period_ms`` milliseconds,
  so the bucket refills at ``refill_tokens / refill_period_ms`` tokens per ms.

A bucket starts full.  Time is supplied by the caller as integer milliseconds
(``now_ms``) and must never go backwards across calls to one limiter, so the
results depend only on the inputs.  Token arithmetic uses :class:`fractions.Fraction`,
so refill math is exact.

:class:`TokenBucketLimiter` offers :meth:`~TokenBucketLimiter.try_acquire`,
which consumes tokens when enough are available, and
:meth:`~TokenBucketLimiter.wait_time_ms`, which estimates the wait without
consuming anything.  Invalid arguments raise :class:`TypeError` or
:class:`ValueError`; an unknown key raises :class:`UnknownBucketKeyError`
(a :class:`TokenBucketError`, itself a :class:`ValueError`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "AcquireResult",
    "BucketConfig",
    "BucketState",
    "BucketStatus",
    "TokenBucketError",
    "TokenBucketLimiter",
    "UnknownBucketKeyError",
    "limiter_from_records",
]

RECORD_FIELDS = frozenset({"key", "capacity", "refill_tokens", "refill_period_ms"})


class TokenBucketError(ValueError):
    """Base class for token bucket errors that are not plain type errors."""


class UnknownBucketKeyError(TokenBucketError):
    """Raised when a key has no configured bucket."""


def _require_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_key(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, not {type(value).__name__}")
    if not value:
        raise ValueError("key must not be empty")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Configuration of one bucket: burst ceiling and refill rate."""

    capacity: int
    refill_tokens: int
    refill_period_ms: int

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, 1)
        _require_int("refill_tokens", self.refill_tokens, 1)
        _require_int("refill_period_ms", self.refill_period_ms, 1)


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket at ``updated_at_ms`` (exact fraction)."""

    tokens: Fraction
    updated_at_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.tokens, Fraction):
            raise TypeError(f"tokens must be a Fraction, not {type(self.tokens).__name__}")
        _require_int("updated_at_ms", self.updated_at_ms, 0)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`TokenBucketLimiter.try_acquire`.

    ``remaining`` is the whole tokens left after the call, and
    ``retry_after_ms`` is 0 when allowed, otherwise the ms until ``cost`` tokens
    are available.
    """

    key: str
    allowed: bool
    cost: int
    remaining: int
    retry_after_ms: int


@dataclass(frozen=True)
class BucketStatus:
    """Whole tokens available for one key at a given time."""

    key: str
    available: int
    capacity: int


class TokenBucketLimiter:
    """Rate limiter holding one token bucket per configured key."""

    def __init__(self, configs: Mapping[str, BucketConfig]) -> None:
        if not isinstance(configs, Mapping):
            raise TypeError(f"configs must be a mapping, not {type(configs).__name__}")
        checked: dict[str, BucketConfig] = {}
        for key, config in configs.items():
            _require_key(key)
            if not isinstance(config, BucketConfig):
                raise TypeError(
                    f"config for {key!r} must be a BucketConfig, not {type(config).__name__}"
                )
            checked[key] = config
        self._configs: dict[str, BucketConfig] = dict(sorted(checked.items()))
        self._states: dict[str, BucketState] = {
            key: BucketState(tokens=Fraction(config.capacity), updated_at_ms=0)
            for key, config in self._configs.items()
        }
        self._clock_ms: int | None = None

    def keys(self) -> tuple[str, ...]:
        """Configured keys in sorted order."""
        return tuple(self._configs)

    def try_acquire(self, key: str, now_ms: int, cost: int = 1) -> AcquireResult:
        """Consume ``cost`` tokens for ``key`` if available at ``now_ms``."""
        config = self._config(key)
        cost = _require_int("cost", cost, 1)
        if cost > config.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {config.capacity} of {key!r}")
        now = self._check_now(now_ms)
        available = self._refilled(key, now)
        if available >= cost:
            tokens = available - cost
            allowed, retry = True, 0
        else:
            tokens = available
            allowed, retry = False, _wait_ms(config, available, cost)
        self._states[key] = BucketState(tokens=tokens, updated_at_ms=now)
        self._clock_ms = now
        return AcquireResult(
            key=key,
            allowed=allowed,
            cost=cost,
            remaining=math.floor(tokens),
            retry_after_ms=retry,
        )

    def wait_time_ms(self, key: str, now_ms: int, cost: int = 1) -> int:
        """Milliseconds until ``cost`` tokens are available; 0 if already available.

        Does not consume tokens.
        """
        config = self._config(key)
        cost = _require_int("cost", cost, 1)
        if cost > config.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {config.capacity} of {key!r}")
        now = self._check_now(now_ms)
        return _wait_ms(config, self._refilled(key, now), cost)

    def available_tokens(self, key: str, now_ms: int) -> int:
        """Whole tokens available for ``key`` at ``now_ms``. Does not consume."""
        self._config(key)
        now = self._check_now(now_ms)
        return math.floor(self._refilled(key, now))

    def status(self, now_ms: int) -> tuple[BucketStatus, ...]:
        """Availability of every key at ``now_ms``, sorted by key."""
        now = self._check_now(now_ms)
        return tuple(
            BucketStatus(
                key=key,
                available=math.floor(self._refilled(key, now)),
                capacity=config.capacity,
            )
            for key, config in self._configs.items()
        )

    def _config(self, key: str) -> BucketConfig:
        _require_key(key)
        try:
            return self._configs[key]
        except KeyError:
            raise UnknownBucketKeyError(f"no bucket configured for key {key!r}") from None

    def _check_now(self, now_ms: Any) -> int:
        now = _require_int("now_ms", now_ms, 0)
        if self._clock_ms is not None and now < self._clock_ms:
            raise ValueError(f"now_ms {now} is before the last call at {self._clock_ms}")
        return now

    def _refilled(self, key: str, now: int) -> Fraction:
        config = self._configs[key]
        state = self._states[key]
        gained = Fraction(now - state.updated_at_ms) * config.refill_tokens
        gained /= config.refill_period_ms
        return min(Fraction(config.capacity), state.tokens + gained)


def _wait_ms(config: BucketConfig, available: Fraction, cost: int) -> int:
    deficit = Fraction(cost) - available
    if deficit <= 0:
        return 0
    return math.ceil(deficit * config.refill_period_ms / config.refill_tokens)


def limiter_from_records(records: Any) -> TokenBucketLimiter:
    """Build a limiter from a list or tuple of records.

    Each record is a mapping with exactly the keys ``key``, ``capacity``,
    ``refill_tokens`` and ``refill_period_ms``.  Duplicate keys are rejected.
    """
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"records must be a list or tuple, not {type(records).__name__}")
    configs: dict[str, BucketConfig] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, not {type(record).__name__}")
        fields = set(record.keys())
        if fields != RECORD_FIELDS:
            missing = sorted(RECORD_FIELDS - fields, key=str)
            extra = sorted(fields - RECORD_FIELDS, key=str)
            raise ValueError(f"record {index} missing fields {missing} or has unknown {extra}")
        key = _require_key(record["key"])
        if key in configs:
            raise ValueError(f"duplicate key {key!r} in record {index}")
        configs[key] = BucketConfig(
            capacity=record["capacity"],
            refill_tokens=record["refill_tokens"],
            refill_period_ms=record["refill_period_ms"],
        )
    return TokenBucketLimiter(configs)
