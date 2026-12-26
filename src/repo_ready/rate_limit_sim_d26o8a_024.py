"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied float
timestamps (seconds) so that simulations are reproducible and never consult
the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and starts full, so bursts up to ``capacity`` are absorbed.
* :class:`SlidingWindowCounter` keeps request counts for the current and
  previous fixed windows (aligned to multiples of ``window_s``) and weights the
  previous count by how much of it still overlaps the sliding window.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.  Invalid
parameters and non-monotonic timestamps fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so that waiting exactly ``retry_after_s``
# is always enough for the retried request to be allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("timestamp must be a non-negative finite number")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket holding at most ``capacity`` tokens, refilled continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._clock = _MonotonicClock()
        self._refilled_at: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        now = self._clock.advance(timestamp)
        if self._refilled_at is not None:
            elapsed = now - self._refilled_at
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._refilled_at = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_start = 0.0
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, now: float) -> None:
        start = math.floor(now / self.window_s) * self.window_s
        if start == self._window_start:
            return
        if start - self._window_start == self.window_s:
            self._previous = self._current
        else:
            self._previous = 0.0
        self._current = 0.0
        self._window_start = start

    def _weighted(self, now: float) -> float:
        overlap = 1.0 - (now - self._window_start) / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        # Within the current window the weighted count decays linearly as the
        # previous window slides out; solve for when it leaves room for ``cost``.
        room = self.limit - cost - self._current
        if room >= 0 and self._previous > 0:
            fraction = 1.0 - room / self._previous
            ready = self._window_start + self.window_s * fraction
            if ready < self._window_start + self.window_s:
                return max(0.0, ready - now)
        # Otherwise wait for the next window, where the current count becomes
        # the previous one and decays in the same way.
        next_start = self._window_start + self.window_s
        fraction = 0.0
        if self._current > 0:
            fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return next_start + self.window_s * fraction - now

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        now = self._clock.advance(timestamp)
        self._roll(now)

        weighted = self._weighted(now)
        if weighted + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - weighted - cost)
            return Decision(now, cost, True, 0.0, remaining)
        remaining = max(0.0, self.limit - weighted)
        return Decision(now, cost, False, self._retry_after(now, cost), remaining)


def simulate(
    limiter: Limiter, trace: Iterable[float | tuple[float, float]]
) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and summarise the decisions.

    Each trace entry is either a timestamp (cost 1) or a ``(timestamp, cost)``
    pair.  Timestamps must be non-decreasing; otherwise ``ValueError`` is
    raised before any request is applied.
    """
    requests: list[tuple[float, float]] = []
    previous: float | None = None
    for entry in trace:
        if isinstance(entry, tuple):
            if len(entry) != 2:
                raise ValueError("trace entries must be timestamp or (timestamp, cost)")
            timestamp, cost = entry
        else:
            timestamp, cost = entry, 1.0
        timestamp = _timestamp(timestamp)
        if previous is not None and timestamp < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = timestamp
        requests.append((timestamp, _positive("cost", cost)))

    decisions = tuple(limiter.acquire(timestamp, cost) for timestamp, cost in requests)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
