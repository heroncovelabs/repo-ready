"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller -- no wall-clock calls are made, so every
simulation is reproducible:

- :class:`TokenBucket`: a bucket holding at most ``capacity`` tokens that
  refills continuously at ``rate_per_s`` tokens per second.  It starts full, so
  bursts of up to ``capacity`` requests are absorbed immediately.
- :class:`SlidingWindowCounter`: the classic sliding-window-counter
  approximation.  Time is split into fixed windows of ``window_s`` seconds
  aligned to ``0``; the estimated usage at time ``t`` is
  ``previous_count * (1 - elapsed_fraction) + current_count``.

Each call to ``try_acquire(timestamp, cost)`` returns a :class:`Decision` with
the allow/deny outcome, the ``retry_after_s`` delay after which the same
request would be allowed (``0.0`` when allowed), and the remaining quota.
:func:`simulate` replays a whole trace and aggregates rejection statistics
into a :class:`SimulationResult`.

Invalid parameters fail closed with :class:`ValueError`: rates, capacities,
limits, windows and costs must be finite and positive, a cost may not exceed
the limiter's capacity, and timestamps must be finite and non-decreasing.

Comparisons use a tolerance of ``1e-9`` so that retrying exactly
``retry_after_s`` later is allowed despite floating-point rounding.

Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "Decision",
    "Limiter",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

_EPSILON = 1e-9

TraceEntry = float | tuple[float, float]


@dataclass(frozen=True)
class Decision:
    """The outcome of one request against a limiter.

    ``remaining`` is the quota left after the decision (tokens for a token
    bucket, estimated free slots for a sliding window counter).
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions of a trace plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


def _require_cost(cost: float, capacity: float) -> float:
    cost = _require_positive("cost", cost)
    if cost > capacity:
        raise ValueError(f"cost {cost!r} exceeds capacity {capacity!r} and can never be allowed")
    return cost


class _Clock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        timestamp = _require_timestamp(timestamp)
        if self._last is not None and timestamp < self._last:
            raise ValueError(f"timestamp {timestamp!r} precedes previous timestamp {self._last!r}")
        self._last = timestamp
        return timestamp


class TokenBucket:
    """Token bucket refilling at ``rate_per_s`` up to ``capacity`` tokens."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._refilled_at: float | None = None
        self._clock = _Clock()

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_cost(cost, self.capacity)
        now = self._clock.advance(timestamp)
        if self._refilled_at is not None:
            elapsed = now - self._refilled_at
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._refilled_at = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after_s = (cost - self._tokens) / self.rate_per_s
        return Decision(now, cost, False, retry_after_s, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._clock = _Clock()

    def _roll(self, now: float) -> None:
        # The tolerance keeps ``t + retry_after_s`` from rounding back into the
        # window that caused the rejection.
        index = math.floor(now / self.window_s + _EPSILON)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        assert self._window_index is not None
        elapsed_fraction = (now - self._window_index * self.window_s) / self.window_s
        weight = min(1.0, max(0.0, 1.0 - elapsed_fraction))
        return self._previous * weight + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_index is not None
        budget = self.limit - cost
        window_start = self._window_index * self.window_s
        if self._current <= budget + _EPSILON:
            # Denied only because of the previous window's weight, which decays
            # linearly within the current window.
            fraction = 1.0 - (budget - self._current) / self._previous
            return max(0.0, window_start + fraction * self.window_s - now)
        # The current window alone is too full: wait until the next window,
        # where the current count becomes the decaying previous count.
        fraction = max(0.0, 1.0 - budget / self._current)
        return max(0.0, window_start + (1.0 + fraction) * self.window_s - now)

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_cost(cost, self.limit)
        now = self._clock.advance(timestamp)
        self._roll(now)

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, cost, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, cost, False, self._retry_after(now, cost), remaining)


def _normalize_trace(trace: Iterable[TraceEntry]) -> list[tuple[float, float]]:
    entries: list[tuple[float, float]] = []
    previous: float | None = None
    for entry in trace:
        if isinstance(entry, tuple):
            if len(entry) != 2:
                raise ValueError(f"trace entry must be (timestamp, cost), got {entry!r}")
            timestamp, cost = entry
        else:
            timestamp, cost = entry, 1.0
        timestamp = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if previous is not None and timestamp < previous:
            raise ValueError(f"trace is not monotonic: {timestamp!r} follows {previous!r}")
        previous = timestamp
        entries.append((timestamp, cost))
    return entries


def simulate(limiter: Limiter, trace: Iterable[TraceEntry]) -> SimulationResult:
    """Replay ``trace`` against ``limiter`` and aggregate the decisions.

    Each trace entry is either a timestamp (cost ``1.0``) or a
    ``(timestamp, cost)`` pair.  Entry shapes, timestamps, positive costs and
    monotonic ordering are validated before any request is applied, so such
    an invalid trace leaves the limiter untouched.
    """
    entries = _normalize_trace(trace)
    decisions = tuple(limiter.try_acquire(timestamp, cost) for timestamp, cost in entries)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
