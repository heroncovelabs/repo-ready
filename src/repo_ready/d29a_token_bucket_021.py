"""Deterministic multi-key token bucket rate limiter (variant d29a-021).

Pure standard library.  Time is injected by the caller as a non-negative
number of seconds (``now``), so behaviour never depends on the wall clock.

Each key owns a :class:`BucketState` holding:

- ``capacity``: the burst ceiling, the maximum number of tokens held;
- ``refill_rate``: tokens added per second, capped at ``capacity``;
- ``tokens``: the tokens currently available;
- ``updated_at``: the time at which ``tokens`` was last brought up to date.

A bucket starts full.  Refill is continuous: ``elapsed * refill_rate`` tokens
are added since the last update, never exceeding ``capacity``.  Requests for
more tokens than ``capacity`` can never be satisfied and are rejected with
:class:`ValueError`.

:class:`MultiKeyTokenBucket` manages many independent buckets keyed by
non-empty strings.  Keys are reported in sorted order so output is stable.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

__all__ = [
    "AcquireResult",
    "BucketState",
    "MultiKeyTokenBucket",
    "refill",
    "wait_time",
]


def _check_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    result = float(value)
    if math.isnan(result) or math.isinf(result):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return result


def _check_time(value: object, field: str) -> float:
    result = _check_number(value, field)
    if result < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return result


def _check_key(key: object) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"key must be a non-empty string, got {key!r}")
    return key


@dataclass(frozen=True)
class BucketState:
    """Immutable snapshot of one bucket."""

    capacity: float
    refill_rate: float
    tokens: float
    updated_at: float


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of an acquire attempt.

    ``allowed`` is True when tokens were taken; ``tokens`` is the balance
    after the attempt; ``wait_seconds`` is 0.0 when allowed, otherwise the
    time until the request could succeed.
    """

    key: str
    allowed: bool
    tokens: float
    wait_seconds: float


def _validate_bucket(capacity: object, refill_rate: object) -> tuple[float, float]:
    cap = _check_number(capacity, "capacity")
    rate = _check_number(refill_rate, "refill_rate")
    if cap <= 0:
        raise ValueError(f"capacity must be positive, got {capacity!r}")
    if rate <= 0:
        raise ValueError(f"refill_rate must be positive, got {refill_rate!r}")
    return cap, rate


def refill(state: BucketState, now: object) -> BucketState:
    """Return ``state`` brought up to ``now``, with tokens capped at capacity.

    ``now`` must not be earlier than ``state.updated_at``.
    """
    current = _check_time(now, "now")
    if current < state.updated_at:
        raise ValueError(
            f"now ({current}) is earlier than last update ({state.updated_at})"
        )
    elapsed = current - state.updated_at
    tokens = min(state.capacity, state.tokens + elapsed * state.refill_rate)
    return replace(state, tokens=tokens, updated_at=current)


def wait_time(state: BucketState, cost: object, now: object) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (0.0 if now)."""
    need = _check_number(cost, "cost")
    if need <= 0:
        raise ValueError(f"cost must be positive, got {cost!r}")
    if need > state.capacity:
        raise ValueError(
            f"cost ({need}) exceeds capacity ({state.capacity}); it can never be served"
        )
    current = refill(state, now)
    deficit = need - current.tokens
    if deficit <= 0:
        return 0.0
    return deficit / state.refill_rate


class MultiKeyTokenBucket:
    """Independent token buckets keyed by string, with a shared clock argument.

    Buckets are created lazily on first use with the capacity and refill
    rate given to :meth:`configure`, or the defaults passed to the
    constructor.
    """

    def __init__(self, capacity: object, refill_rate: object) -> None:
        self._default_capacity, self._default_rate = _validate_bucket(
            capacity, refill_rate
        )
        self._buckets: dict[str, BucketState] = {}

    def configure(self, key: str, capacity: object, refill_rate: object) -> None:
        """Create or reset the bucket for ``key``; it starts full at time 0."""
        _check_key(key)
        cap, rate = _validate_bucket(capacity, refill_rate)
        self._buckets[key] = BucketState(cap, rate, cap, 0.0)

    def _state(self, key: str, now: float) -> BucketState:
        state = self._buckets.get(key)
        if state is None:
            cap = self._default_capacity
            state = BucketState(cap, self._default_rate, cap, now)
            self._buckets[key] = state
        return refill(state, now)

    def acquire(self, key: str, now: object, cost: object = 1) -> AcquireResult:
        """Take ``cost`` tokens from ``key`` at ``now`` if available.

        Denied requests leave the bucket's tokens untouched (apart from the
        refill to ``now``) and report the wait until they could succeed.
        """
        _check_key(key)
        current_time = _check_time(now, "now")
        need = _check_number(cost, "cost")
        if need <= 0:
            raise ValueError(f"cost must be positive, got {cost!r}")
        state = self._state(key, current_time)
        if need > state.capacity:
            raise ValueError(
                f"cost ({need}) exceeds capacity ({state.capacity}) for key {key!r}"
            )
        if state.tokens >= need:
            state = replace(state, tokens=state.tokens - need)
            self._buckets[key] = state
            return AcquireResult(key, True, state.tokens, 0.0)
        self._buckets[key] = state
        return AcquireResult(
            key, False, state.tokens, (need - state.tokens) / state.refill_rate
        )

    def wait_time(self, key: str, now: object, cost: object = 1) -> float:
        """Seconds until ``cost`` tokens could be taken from ``key``."""
        _check_key(key)
        current_time = _check_time(now, "now")
        state = self._state(key, current_time)
        self._buckets[key] = state
        return wait_time(state, cost, current_time)

    def snapshot(self, key: str) -> BucketState:
        """Return the stored state for ``key`` (KeyError if unknown)."""
        _check_key(key)
        return self._buckets[key]

    def keys(self) -> list[str]:
        """All known keys in sorted order."""
        return sorted(self._buckets)

    def acquire_many(
        self, requests: Iterable[Mapping[str, object]], now: object
    ) -> list[AcquireResult]:
        """Apply each ``{"key": ..., "cost": ...}`` request in order at ``now``.

        ``cost`` is optional and defaults to 1.  Malformed records raise
        :class:`ValueError` before any tokens are taken for them.
        """
        current_time = _check_time(now, "now")
        results: list[AcquireResult] = []
        for index, record in enumerate(requests):
            if not isinstance(record, Mapping):
                raise ValueError(f"request {index} must be a mapping, got {record!r}")
            if "key" not in record:
                raise ValueError(f"request {index} has no key")
            cost = record.get("cost", 1)
            results.append(self.acquire(record["key"], current_time, cost))  # type: ignore[arg-type]
        return results
