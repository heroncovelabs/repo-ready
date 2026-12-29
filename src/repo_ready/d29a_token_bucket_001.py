"""Deterministic multi-key token bucket rate limiter (variant d29a-001).

Each key owns an independent bucket that starts full, holds at most
``capacity`` tokens (the burst ceiling) and refills continuously at
``refill_rate`` tokens per second.  Time is always supplied by the caller as
``now`` (seconds, float), so identical call sequences always produce identical
results; the module never reads a clock.

Public API:

- :class:`TokenBucketConfig` - validated, frozen bucket parameters.
- :class:`AcquireResult` - outcome of one acquisition attempt.
- :class:`MultiKeyTokenBucket` - per-key limiter with wait-time estimates.
- :func:`refill_tokens` and :func:`wait_seconds` - pure refill/wait math.

Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "AcquireResult",
    "MultiKeyTokenBucket",
    "TokenBucketConfig",
    "refill_tokens",
    "wait_seconds",
]


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}")
    return number


def _require_positive(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be > 0, got {number!r}")
    return number


def _require_non_negative(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number < 0:
        raise ValueError(f"{name} must be >= 0, got {number!r}")
    return number


def _require_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key.strip():
        raise ValueError("key must be a non-empty string")
    return key


def refill_tokens(tokens: float, elapsed: float, refill_rate: float, capacity: float) -> float:
    """Return the token level after ``elapsed`` seconds of refill, capped at ``capacity``."""
    level = _require_non_negative("tokens", tokens)
    seconds = _require_non_negative("elapsed", elapsed)
    rate = _require_non_negative("refill_rate", refill_rate)
    ceiling = _require_positive("capacity", capacity)
    if level > ceiling:
        raise ValueError(f"tokens ({level!r}) must not exceed capacity ({ceiling!r})")
    return min(ceiling, level + seconds * rate)


def wait_seconds(tokens: float, cost: float, refill_rate: float) -> float:
    """Return seconds until ``cost`` tokens are available; ``0.0`` if already available."""
    level = _require_non_negative("tokens", tokens)
    needed = _require_positive("cost", cost)
    rate = _require_positive("refill_rate", refill_rate)
    if level >= needed:
        return 0.0
    return (needed - level) / rate


@dataclass(frozen=True)
class TokenBucketConfig:
    """Bucket parameters: ``capacity`` is the burst ceiling, ``refill_rate`` is tokens per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        _require_positive("capacity", self.capacity)
        _require_positive("refill_rate", self.refill_rate)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquisition: tokens left afterwards and seconds until a retry would succeed."""

    key: str
    allowed: bool
    remaining: float
    retry_after: float


class MultiKeyTokenBucket:
    """Independent token buckets keyed by non-empty strings.

    A key that has never been seen starts with a full bucket.  ``now`` must
    never decrease for a given key.
    """

    def __init__(self, config: TokenBucketConfig) -> None:
        if not isinstance(config, TokenBucketConfig):
            raise TypeError(f"config must be a TokenBucketConfig, got {type(config).__name__}")
        self._config = config
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, updated_at)

    @property
    def config(self) -> TokenBucketConfig:
        return self._config

    def _level(self, key: str, now: float) -> float:
        """Return the refilled token level for ``key`` at ``now`` without storing it."""
        capacity = float(self._config.capacity)
        if key not in self._buckets:
            return capacity
        tokens, updated_at = self._buckets[key]
        if now < updated_at:
            raise ValueError(
                f"now ({now!r}) must not be earlier than the last update ({updated_at!r}) for key {key!r}"
            )
        return refill_tokens(tokens, now - updated_at, float(self._config.refill_rate), capacity)

    def _check_cost(self, cost: object) -> float:
        value = _require_positive("cost", cost)
        if value > float(self._config.capacity):
            raise ValueError(
                f"cost ({value!r}) exceeds burst capacity ({float(self._config.capacity)!r})"
            )
        return value

    def tokens_available(self, key: str, now: float) -> float:
        """Return the refilled token level for ``key`` at ``now`` (does not consume)."""
        key = _require_key(key)
        now = _require_number("now", now)
        return self._level(key, now)

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Return seconds from ``now`` until ``cost`` tokens are available for ``key``."""
        key = _require_key(key)
        now = _require_number("now", now)
        needed = self._check_cost(cost)
        level = self._level(key, now)
        return wait_seconds(level, needed, float(self._config.refill_rate))

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> AcquireResult:
        """Consume ``cost`` tokens for ``key`` if available; otherwise report the retry delay."""
        key = _require_key(key)
        now = _require_number("now", now)
        needed = self._check_cost(cost)
        level = self._level(key, now)
        if level >= needed:
            remaining = level - needed
            self._buckets[key] = (remaining, now)
            return AcquireResult(key=key, allowed=True, remaining=remaining, retry_after=0.0)
        self._buckets[key] = (level, now)
        retry = wait_seconds(level, needed, float(self._config.refill_rate))
        return AcquireResult(key=key, allowed=False, remaining=level, retry_after=retry)

    def acquire_many(
        self, requests: Iterable[tuple[str, float]], now: float
    ) -> tuple[AcquireResult, ...]:
        """Process ``(key, cost)`` records in order at the same ``now``.

        Malformed records raise ``TypeError`` (wrong shape or type) or
        ``ValueError`` (bad key or cost) before any record is applied.
        """
        now = _require_number("now", now)
        records: list[tuple[str, float]] = []
        for index, record in enumerate(requests):
            if not isinstance(record, tuple) or len(record) != 2:
                raise TypeError(f"request {index} must be a (key, cost) tuple, got {record!r}")
            key = _require_key(record[0])
            cost = self._check_cost(record[1])
            records.append((key, cost))
        return tuple(self.try_acquire(key, now, cost) for key, cost in records)

    def snapshot(self, now: float) -> tuple[tuple[str, float], ...]:
        """Return ``(key, tokens)`` pairs for every stored key at ``now``, sorted by key."""
        now = _require_number("now", now)
        return tuple((key, self._level(key, now)) for key in sorted(self._buckets))
