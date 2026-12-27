"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so no wall clock is involved and
every run is reproducible:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate`` tokens per second.  Bursts up to the capacity are
  absorbed immediately; after that requests are paced by the refill rate.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  seconds.  It keeps counts for the current and previous fixed windows and
  estimates the sliding count by weighting the previous window by the share
  of it that still overlaps the sliding window.

Each call to ``acquire`` returns a :class:`Decision` with the allow/deny
verdict, ``retry_after_s`` (how long to wait, assuming no other traffic,
before the same request would be allowed) and the remaining quota.
:func:`simulate` replays a trace through a limiter and aggregates the
decisions into a :class:`SimulationReport`; :func:`bursty_trace` builds
evenly spaced bursts for such traces.

All invalid input (non-positive or non-finite rates, capacities and costs,
costs that could never fit, timestamps that go backwards) raises
``ValueError`` before any limiter state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance for float accumulation when comparing tokens or counts to a cost.
EPSILON = 1e-9


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


def _check_monotonic(last: float | None, timestamp: float) -> None:
    if last is not None and timestamp < last:
        raise ValueError(
            f"timestamps must be non-decreasing: {timestamp!r} < {last!r}"
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: verdict, wait hint and remaining quota."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucket:
    """Token bucket starting full with ``capacity`` tokens, refilled at ``rate``/s."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        _check_monotonic(self._last, timestamp)

        if self._last is not None:
            refilled = self._tokens + (timestamp - self._last) * self.rate
            self._tokens = min(self.capacity, refilled)
        self._last = timestamp

        if self._tokens + EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, timestamp: float) -> None:
        window = math.floor(timestamp / self.window_s)
        if self._window is None or window > self._window + 1:
            self._previous = 0.0
            self._current = 0.0
        elif window == self._window + 1:
            self._previous = self._current
            self._current = 0.0
        self._window = window

    def _estimate(self, timestamp: float) -> float:
        assert self._window is not None
        elapsed = timestamp - self._window * self.window_s
        overlap = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * overlap + self._current

    def _retry_after(self, timestamp: float, cost: float) -> float:
        assert self._window is not None
        start = self._window * self.window_s
        if self._current + cost <= self.limit + EPSILON:
            # Fits once enough of the previous window has slid out.
            share = 1.0 - (self.limit - self._current - cost) / self._previous
            return max(0.0, start + share * self.window_s - timestamp)
        # Must wait for the next window, where the current count decays.
        share = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return start + (1.0 + share) * self.window_s - timestamp

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        _check_monotonic(self._last, timestamp)

        self._advance(timestamp)
        self._last = timestamp
        estimate = self._estimate(timestamp)
        if estimate + cost <= self.limit + EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(timestamp, True, 0.0, remaining)
        retry_after = self._retry_after(timestamp, cost)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimate))


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
    cost: float = 1.0,
) -> SimulationReport:
    """Replay ``timestamps`` through ``limiter``, each request costing ``cost``.

    The whole trace is validated before the limiter is touched, so a bad
    trace leaves the limiter unchanged.
    """
    trace = [_timestamp(t) for t in timestamps]
    for previous, current in zip(trace, trace[1:]):
        _check_monotonic(previous, current)

    decisions = tuple(limiter.acquire(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = len(decisions) - allowed
    return SimulationReport(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )


def bursty_trace(
    burst_size: int,
    bursts: int,
    interval_s: float,
    start: float = 0.0,
    spacing_s: float = 0.0,
) -> list[float]:
    """Timestamps for ``bursts`` bursts of ``burst_size`` requests.

    Bursts begin every ``interval_s`` seconds from ``start``; requests within
    a burst are ``spacing_s`` apart (0 means simultaneous).
    """
    for name, value in (("burst_size", burst_size), ("bursts", bursts)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    interval_s = _positive("interval_s", interval_s)
    start = _timestamp(start)
    if isinstance(spacing_s, bool) or not isinstance(spacing_s, (int, float)):
        raise ValueError(f"spacing_s must be a number, got {spacing_s!r}")
    if not math.isfinite(spacing_s) or spacing_s < 0:
        raise ValueError(f"spacing_s must be non-negative, got {spacing_s!r}")
    if (burst_size - 1) * spacing_s >= interval_s:
        raise ValueError("bursts would overlap: spacing_s too large for interval_s")
    return [
        start + b * interval_s + i * spacing_s
        for b in range(bursts)
        for i in range(burst_size)
    ]
