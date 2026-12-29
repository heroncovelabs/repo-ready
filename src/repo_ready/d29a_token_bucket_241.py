"""Deterministic multi-key token bucket rate limiter with burst ceilings.

``TokenBucketLimiter`` keeps one bucket per string key.  Each bucket starts
full (``burst`` tokens), refills continuously at ``rate`` tokens per second and
never holds more than ``burst`` tokens.  Time is supplied by the caller as a
number of seconds, so identical call sequences always produce identical
results; the module never reads a clock.

``acquire`` spends tokens when enough are available and otherwise reports how
long the caller should wait (``wait_time``).  ``acquire_many`` validates a batch
of ``(key, cost)`` records up front and applies them in input order.

Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "AcquireResult",
    "BucketSnapshot",
    "TokenBucketLimiter",
]

# Tolerance for float rounding when comparing token counts against a cost.
_EPSILON = 1e-9


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one ``acquire`` attempt.

    ``tokens`` is the balance left after the attempt, and ``wait_seconds`` is
    ``0.0`` when allowed, otherwise the estimated seconds until ``cost`` tokens
    are available.
    """

    key: str
    allowed: bool
    tokens: float
    wait_seconds: float


@dataclass(frozen=True)
class BucketSnapshot:
    """Read-only view of one bucket at a given time."""

    key: str
    tokens: float
    capacity: int


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


def _check_time(now: object) -> float:
    if isinstance(now, bool) or not isinstance(now, (int, float)):
        raise TypeError(f"now must be a real number, got {type(now).__name__}")
    value = float(now)
    if not math.isfinite(value):
        raise ValueError("now must be a finite number")
    return value


def _check_cost(cost: object) -> int:
    if isinstance(cost, bool) or not isinstance(cost, int):
        raise TypeError(f"cost must be an int, got {type(cost).__name__}")
    if cost < 1:
        raise ValueError("cost must be at least 1")
    return cost


class TokenBucketLimiter:
    """Multi-key token bucket limiter with a shared rate and burst ceiling."""

    def __init__(self, rate: float, burst: int) -> None:
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise TypeError(f"rate must be a real number, got {type(rate).__name__}")
        rate_value = float(rate)
        if not math.isfinite(rate_value) or rate_value <= 0:
            raise ValueError("rate must be a finite number greater than 0")
        if isinstance(burst, bool) or not isinstance(burst, int):
            raise TypeError(f"burst must be an int, got {type(burst).__name__}")
        if burst < 1:
            raise ValueError("burst must be at least 1")
        self._rate = rate_value
        self._burst = burst
        # key -> (tokens, time of last update)
        self._state: dict[str, tuple[float, float]] = {}

    @property
    def rate(self) -> float:
        """Tokens added per second."""
        return self._rate

    @property
    def burst(self) -> int:
        """Maximum number of tokens a bucket can hold."""
        return self._burst

    def _refilled(self, key: str, now: float) -> float:
        """Return the balance of ``key`` at ``now`` without storing it."""
        state = self._state.get(key)
        if state is None:
            return float(self._burst)
        tokens, last = state
        if now < last:
            raise ValueError(f"now ({now}) is earlier than the last update for key {key!r} ({last})")
        return min(float(self._burst), tokens + (now - last) * self._rate)

    def available(self, key: str, now: float) -> float:
        """Return the tokens available for ``key`` at ``now`` (no state change)."""
        key = _check_key(key)
        now = _check_time(now)
        return self._refilled(key, now)

    def wait_time(self, key: str, now: float, cost: int = 1) -> float:
        """Return seconds until ``cost`` tokens are available (``0.0`` if now)."""
        key = _check_key(key)
        now = _check_time(now)
        cost = self._check_cost_for_burst(cost)
        tokens = self._refilled(key, now)
        return self._wait_for(tokens, cost)

    def acquire(self, key: str, now: float, cost: int = 1) -> AcquireResult:
        """Try to spend ``cost`` tokens from ``key`` at time ``now``."""
        key = _check_key(key)
        now = _check_time(now)
        cost = self._check_cost_for_burst(cost)
        return self._apply(key, now, cost)

    def acquire_many(
        self, requests: Iterable[tuple[str, int]], now: float
    ) -> list[AcquireResult]:
        """Apply ``(key, cost)`` records in order at time ``now``.

        Every record is validated before any bucket changes, so a malformed
        record raises without consuming tokens for earlier records.
        """
        now = _check_time(now)
        checked: list[tuple[str, int]] = []
        for index, record in enumerate(requests):
            if not isinstance(record, (tuple, list)) or len(record) != 2:
                raise ValueError(f"record {index} must be a (key, cost) pair")
            key = _check_key(record[0])
            cost = self._check_cost_for_burst(record[1])
            checked.append((key, cost))
        return [self._apply(key, now, cost) for key, cost in checked]

    def reset(self, key: str) -> None:
        """Forget ``key`` so its bucket starts full again."""
        key = _check_key(key)
        self._state.pop(key, None)

    def keys(self) -> list[str]:
        """Return the tracked keys in sorted order."""
        return sorted(self._state)

    def snapshot(self, now: float) -> list[BucketSnapshot]:
        """Return the balance of every tracked key at ``now``, sorted by key."""
        now = _check_time(now)
        return [
            BucketSnapshot(key=key, tokens=self._refilled(key, now), capacity=self._burst)
            for key in sorted(self._state)
        ]

    def _check_cost_for_burst(self, cost: object) -> int:
        checked = _check_cost(cost)
        if checked > self._burst:
            raise ValueError(f"cost ({checked}) exceeds burst ({self._burst})")
        return checked

    def _wait_for(self, tokens: float, cost: int) -> float:
        if tokens + _EPSILON >= cost:
            return 0.0
        return (cost - tokens) / self._rate

    def _apply(self, key: str, now: float, cost: int) -> AcquireResult:
        tokens = self._refilled(key, now)
        wait = self._wait_for(tokens, cost)
        allowed = wait == 0.0
        if allowed:
            tokens = max(0.0, tokens - cost)
        self._state[key] = (tokens, now)
        return AcquireResult(key=key, allowed=allowed, tokens=tokens, wait_seconds=wait)
