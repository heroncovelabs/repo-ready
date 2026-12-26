"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) so simulations are reproducible and never consult the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per allowed request, so bursts up to
  ``capacity`` are absorbed.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, and allows at most ``limit`` requests per ``window_s`` seconds.

:func:`simulate` replays a trace of request timestamps against a limiter and
returns per-request decisions plus aggregate rejection statistics.

Invalid parameters, non-finite values and timestamps that go backwards fail
closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absolute tolerance so a request retried exactly ``retry_after_s`` later is
# not denied because of floating-point rounding.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the capacity left after the decision (tokens for a token
    bucket, requests for a sliding window).  ``retry_after_s`` is ``0.0`` when
    allowed, otherwise the delay after which the same request would succeed
    if no other requests arrive.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate statistics over a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_consecutive_rejections: int


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate stats for a simulated trace."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token bucket starting full with ``capacity`` tokens."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide a request of ``cost`` tokens arriving at ``timestamp``."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity")
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._window_start: float | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        # Track windows by integer index so adjacency is exact under float math.
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0.0
            self._current = 0.0
        self._window_index = index
        self._window_start = index * self.window_s

    def _estimate(self, now: float) -> float:
        assert self._window_start is not None
        overlap = 1.0 - (now - self._window_start) / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_start is not None
        elapsed = now - self._window_start
        # Within the current window, the previous window's weight decays.
        if self._previous > 0:
            needed = self.window_s * (1.0 - (self.limit - self._current - cost) / self._previous)
            if needed < self.window_s:
                return max(0.0, needed - elapsed)
        # Otherwise wait for the next window, where the current count decays.
        next_needed = 0.0
        if self._current > self.limit - cost:
            next_needed = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return (self.window_s - elapsed) + next_needed

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide a request of weight ``cost`` arriving at ``timestamp``."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(
            now, False, self._retry_after(now, cost), max(0.0, self.limit - estimate)
        )


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``trace`` timestamps against ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace raises ``ValueError`` without mutating ``limiter``.
    """
    timestamps = [_timestamp(value) for value in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.request(now, cost) for now in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    longest = streak = 0
    for decision in decisions:
        streak = 0 if decision.allowed else streak + 1
        longest = max(longest, streak)
    stats = SimulationStats(
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_consecutive_rejections=longest,
    )
    return SimulationResult(decisions, stats)
