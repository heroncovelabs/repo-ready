"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) passed
by the caller; nothing reads the wall clock, so a trace always produces the
same decisions.  Timestamps must be finite and non-decreasing; several
requests may share a timestamp to model bursts.

``TokenBucket`` holds up to ``capacity`` tokens and refills continuously at
``rate_per_s``.  ``SlidingWindowCounter`` allows ``limit`` requests per
``window_s`` using the weighted two-window approximation: the previous fixed
window's count is weighted by how much of it still overlaps the sliding window.

Denied requests consume nothing.  Every decision carries ``retry_after_s``,
the minimum wait after which the same request would be allowed (``0.0`` when
allowed), and the quota ``remaining`` after the decision.  ``simulate`` runs a
whole trace and aggregates rejection statistics.  Invalid parameters and
non-monotonic timestamps raise ``ValueError`` before any state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Absorbs float drift so that, e.g., ten 0.1 s refills yield a whole token.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions and aggregate rejection stats for one trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    if last is not None and value < last:
        raise ValueError("timestamps must be non-decreasing")
    return float(value)


def _cost(value: float, maximum: float) -> float:
    cost = _positive("cost", value)
    if cost > maximum:
        raise ValueError("cost exceeds limiter capacity and can never be allowed")
    return cost


class TokenBucket:
    """Token bucket starting full with ``capacity`` tokens."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self.tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _timestamp(timestamp, self._last)
        cost = _cost(cost, self.capacity)
        if self._last is not None:
            elapsed = ts - self._last
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self._last = ts

        if self.tokens + _EPS >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(ts, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Weighted sliding-window counter allowing ``limit`` per ``window_s``.

    Fixed windows start at multiples of ``window_s``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        headroom = self.limit - cost - self._current
        if headroom >= 0 and self._previous > 0:
            # Wait inside this window for the previous window's weight to decay.
            target = (1.0 - headroom / self._previous) * self.window_s
            return max(0.0, target - elapsed)
        # Wait for the next window, where the current count becomes "previous".
        until_next = self.window_s - elapsed
        headroom = self.limit - cost
        if self._current <= headroom:
            return until_next
        return until_next + (1.0 - headroom / self._current) * self.window_s

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _timestamp(timestamp, self._last)
        cost = _cost(cost, self.limit)
        self._last = ts
        self._advance(ts)
        elapsed = ts - self._window_index * self.window_s

        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - self._estimate(elapsed))
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, self._retry_after(elapsed, cost), remaining)


def simulate(
    limiter: Limiter, trace: Sequence[float], cost: float = 1.0
) -> SimulationReport:
    """Run every timestamp in ``trace`` through ``limiter`` in order.

    The whole trace is validated before the limiter is touched.
    """
    last: float | None = None
    for value in trace:
        last = _timestamp(value, last)
    _positive("cost", cost)

    decisions = tuple(limiter.request(ts, cost) for ts in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    return SimulationReport(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
