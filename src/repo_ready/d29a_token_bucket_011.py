"""Deterministic multi-key token bucket rate limiter with burst ceilings.

Pure standard library.  Time is injected by the caller as a number of seconds
(``now``), so nothing reads the wall clock and results are reproducible.

- Each key owns an independent bucket that starts full at ``start`` and holds
  at most ``burst`` tokens.
- Tokens refill continuously at ``rate`` tokens per second, capped at ``burst``.
- :meth:`MultiKeyTokenBucket.try_acquire` spends ``cost`` tokens when available.
- :meth:`MultiKeyTokenBucket.wait_time` estimates the seconds until ``cost``
  tokens are available, without consuming anything.

:func:`replay_requests` runs a batch of ``{"key", "at", "cost"}`` records through
a fresh limiter in deterministic ``(at, key, input order)`` order.

Invalid input raises :class:`TypeError` for wrong types and :class:`ValueError`
for out-of-range or malformed values.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "AcquireResult",
    "BucketState",
    "MultiKeyTokenBucket",
    "refill_tokens",
    "replay_requests",
    "wait_time_seconds",
]

_RECORD_FIELDS = frozenset({"key", "at", "cost"})


@dataclass(frozen=True)
class BucketState:
    """Token count of one bucket and the time (seconds) it was last updated."""

    tokens: float
    updated_at: float


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one replayed request; ``wait_seconds`` is 0.0 when allowed."""

    key: str
    at: float
    cost: int
    allowed: bool
    wait_seconds: float


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_positive_number(name: str, value: object) -> float:
    number = _check_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _check_non_negative_number(name: str, value: object) -> float:
    number = _check_number(name, value)
    if number < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return number


def _check_burst(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"burst must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"burst must be at least 1, got {value!r}")
    return value


def _check_cost(value: object, burst: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"cost must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"cost must be at least 1, got {value!r}")
    if value > burst:
        raise ValueError(f"cost {value} exceeds burst {burst}")
    return value


def _check_key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("key must be a non-empty string")
    return value


def refill_tokens(tokens: float, elapsed: float, rate: float, burst: int) -> float:
    """Return the token count after ``elapsed`` seconds of refill, capped at ``burst``."""
    current = _check_non_negative_number("tokens", tokens)
    if current > burst:
        raise ValueError(f"tokens {tokens!r} exceeds burst {burst}")
    seconds = _check_non_negative_number("elapsed", elapsed)
    per_second = _check_positive_number("rate", rate)
    checked_burst = _check_burst(burst)
    return min(float(checked_burst), current + seconds * per_second)


def wait_time_seconds(tokens: float, cost: int, rate: float) -> float:
    """Return seconds until ``cost`` tokens are available; 0.0 if already available."""
    current = _check_non_negative_number("tokens", tokens)
    per_second = _check_positive_number("rate", rate)
    if isinstance(cost, bool) or not isinstance(cost, int):
        raise TypeError(f"cost must be an int, got {type(cost).__name__}")
    if cost < 1:
        raise ValueError(f"cost must be at least 1, got {cost!r}")
    if current >= cost:
        return 0.0
    return (cost - current) / per_second


class MultiKeyTokenBucket:
    """Rate limiter with one token bucket per key, all sharing ``rate`` and ``burst``."""

    def __init__(self, rate: float, burst: int, *, start: float = 0.0) -> None:
        self._rate = _check_positive_number("rate", rate)
        self._burst = _check_burst(burst)
        self._start = _check_number("start", start)
        self._states: dict[str, BucketState] = {}

    @property
    def rate(self) -> float:
        """Tokens refilled per second."""
        return self._rate

    @property
    def burst(self) -> int:
        """Maximum tokens a bucket can hold."""
        return self._burst

    def keys(self) -> tuple[str, ...]:
        """Keys that have been touched, in sorted order."""
        return tuple(sorted(self._states))

    def available(self, key: str, now: float) -> float:
        """Tokens available for ``key`` at ``now``, without consuming any."""
        return self._refilled(_check_key(key), now).tokens

    def wait_time(self, key: str, now: float, cost: int = 1) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available for ``key``."""
        name = _check_key(key)
        checked_cost = _check_cost(cost, self._burst)
        state = self._refilled(name, now)
        return wait_time_seconds(state.tokens, checked_cost, self._rate)

    def try_acquire(self, key: str, now: float, cost: int = 1) -> bool:
        """Spend ``cost`` tokens for ``key`` at ``now`` if available; return whether allowed."""
        name = _check_key(key)
        checked_cost = _check_cost(cost, self._burst)
        state = self._refilled(name, now)
        allowed = state.tokens >= checked_cost
        tokens = state.tokens - checked_cost if allowed else state.tokens
        self._states[name] = BucketState(tokens=tokens, updated_at=_check_number("now", now))
        return allowed

    def _refilled(self, key: str, now: float) -> BucketState:
        moment = _check_number("now", now)
        state = self._states.get(key, BucketState(tokens=float(self._burst), updated_at=self._start))
        if moment < state.updated_at:
            raise ValueError(
                f"now {moment!r} is earlier than last update {state.updated_at!r} for key {key!r}"
            )
        tokens = refill_tokens(state.tokens, moment - state.updated_at, self._rate, self._burst)
        return BucketState(tokens=tokens, updated_at=moment)


def _parse_record(index: int, record: object) -> tuple[str, float, int]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
    unknown = set(record) - _RECORD_FIELDS
    if unknown:
        raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
    for required in ("key", "at"):
        if required not in record:
            raise ValueError(f"record {index} is missing {required!r}")
    key = _check_key(record["key"])
    at = _check_non_negative_number(f"record {index} at", record["at"])
    cost = record.get("cost", 1)
    return key, at, cost


def replay_requests(
    rate: float,
    burst: int,
    records: Iterable[Mapping[str, object]],
    *,
    start: float = 0.0,
) -> tuple[AcquireResult, ...]:
    """Replay ``{"key", "at", "cost"}`` records through a fresh limiter.

    ``cost`` is optional and defaults to 1.  Every record is validated before any
    is applied.  Requests run in ``(at, key, input order)`` order, and the results
    are returned in that same order.  An empty input gives an empty tuple.
    """
    limiter = MultiKeyTokenBucket(rate, burst, start=start)
    parsed = [_parse_record(index, record) for index, record in enumerate(records)]
    order = sorted(range(len(parsed)), key=lambda i: (parsed[i][1], parsed[i][0], i))
    results: list[AcquireResult] = []
    for i in order:
        key, at, cost = parsed[i]
        checked_cost = _check_cost(cost, limiter.burst)
        wait = limiter.wait_time(key, at, checked_cost)
        allowed = limiter.try_acquire(key, at, checked_cost)
        results.append(
            AcquireResult(
                key=key,
                at=at,
                cost=checked_cost,
                allowed=allowed,
                wait_seconds=0.0 if allowed else wait,
            )
        )
    return tuple(results)
