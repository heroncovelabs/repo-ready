"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never consult
the wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate`` tokens per second.  Bursts up to ``capacity`` are
  absorbed immediately.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current fixed window's count.  Windows are aligned to
  multiples of ``window_s``.

Each request yields a :class:`Decision` with the allow/deny outcome, the
``retry_after_s`` delay after which the same request would be allowed, and
the remaining quota.  :func:`simulate` replays a whole trace and aggregates
rejection statistics.  Invalid parameters, non-finite or decreasing
timestamps fail closed with ``ValueError`` before any state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absorbs float rounding so a request retried exactly after ``retry_after_s``
# is allowed.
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
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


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


def _check_monotonic(timestamps: Iterable[float], last: float | None) -> list[float]:
    checked = []
    for raw in timestamps:
        now = _timestamp(raw)
        if last is not None and now < last:
            raise ValueError("timestamps must be non-decreasing")
        checked.append(now)
        last = now
    return checked


class TokenBucket:
    """Token bucket refilling at ``rate`` tokens/s up to ``capacity``."""

    def __init__(self, rate: float, capacity: float, initial_tokens: float | None = None) -> None:
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            self._tokens = float(initial_tokens)
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` tokens at ``timestamp`` is allowed."""
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        (now,) = _check_monotonic([timestamp], self._last)

        if self._last is not None:
            self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
        self._last = now

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0.0
            self._current = 0.0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        start = self._window_index * self.window_s
        overlap = 1.0 - (now - start) / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        start = self._window_index * self.window_s
        if self._previous > 0 and self._current + cost <= self.limit:
            # The previous window's weight decays enough within this window.
            elapsed = self.window_s * (1.0 - (self.limit - self._current - cost) / self._previous)
            return max(0.0, start + elapsed - now)
        # Wait into the next window, where the current count becomes "previous".
        elapsed = 0.0
        if self._current + cost > self.limit:
            elapsed = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return start + self.window_s + elapsed - now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` units at ``timestamp`` is allowed."""
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        (now,) = _check_monotonic([timestamp], self._last)
        self._last = now
        self._advance(now)

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(now, False, self._retry_after(now, cost), max(0.0, self.limit - estimate))


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Replay request ``timestamps`` through ``limiter`` and aggregate the outcome.

    The whole trace is validated (finite, non-decreasing, not earlier than the
    limiter's last request) before any request is applied.
    """
    trace = _check_monotonic(timestamps, limiter.last_timestamp)
    decisions = tuple(limiter.request(now, cost) for now in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
