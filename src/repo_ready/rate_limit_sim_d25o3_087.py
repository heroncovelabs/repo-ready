"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never consult
the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; a request is allowed when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current window's count.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request decisions together with aggregate rejection statistics.

Invalid parameters and out-of-order timestamps fail closed with
:class:`ValueError` before any limiter state is mutated.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing floating-point drift in refill and weighting arithmetic.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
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
    def attempt(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("timestamp must be a non-negative finite number")
    return number


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self.tokens = self.capacity
        self.last_timestamp: float | None = None

    def attempt(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self.last_timestamp is not None and ts < self.last_timestamp:
            raise ValueError("timestamps must be non-decreasing")

        if self.last_timestamp is not None:
            elapsed = ts - self.last_timestamp
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self.last_timestamp = ts

        if self.tokens + _EPS >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(ts, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter with windows aligned to multiples of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self.window_index: int | None = None
        self.current_count = 0.0
        self.previous_count = 0.0
        self.last_timestamp: float | None = None

    def _roll(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self.window_index is None or index - self.window_index > 1:
            self.previous_count = 0.0
            self.current_count = 0.0
        elif index == self.window_index + 1:
            self.previous_count = self.current_count
            self.current_count = 0.0
        self.window_index = index

    def _estimate(self, ts: float) -> float:
        window_start = self.window_index * self.window_s
        overlap = 1.0 - (ts - window_start) / self.window_s
        return self.previous_count * overlap + self.current_count

    def _retry_after(self, ts: float, cost: float) -> float:
        window_start = self.window_index * self.window_s
        headroom = self.limit - cost
        if self.current_count + cost <= self.limit + _EPS:
            # The previous window's weight decays until enough headroom opens up.
            fraction = 1.0 - (headroom - self.current_count) / self.previous_count
            ready_at = window_start + self.window_s * fraction
        else:
            # Wait for the next window, where the current count becomes the decaying one.
            next_start = window_start + self.window_s
            fraction = max(0.0, 1.0 - headroom / self.current_count)
            ready_at = next_start + self.window_s * fraction
        return max(0.0, ready_at - ts)

    def attempt(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self.last_timestamp is not None and ts < self.last_timestamp:
            raise ValueError("timestamps must be non-decreasing")

        self._roll(ts)
        self.last_timestamp = ts
        estimate = self._estimate(ts)
        if estimate + cost <= self.limit + _EPS:
            self.current_count += cost
            return Decision(ts, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(ts, False, self._retry_after(ts, cost), max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` timestamps through ``limiter`` and summarise the outcome.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter unchanged.
    """
    timestamps = [_timestamp(value) for value in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    _positive("cost", cost)

    decisions = tuple(limiter.attempt(ts, cost) for ts in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
