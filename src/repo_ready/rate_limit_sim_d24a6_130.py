"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) supplied
by the caller; no wall clock is consulted, so identical traces always produce
identical decisions.

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, capped at ``capacity``.
* :class:`SlidingWindowCounter` approximates a rolling window of ``window_s``
  seconds by weighting the previous fixed window's count by its remaining
  overlap with the rolling window and adding the current window's count.

Each request yields a :class:`Decision` with the allow/deny outcome, the
number of seconds to wait before an identical request would be allowed
(``retry_after_s``, ``0.0`` when allowed) and the remaining quota after the
decision.  :func:`simulate` replays a whole trace and aggregates rejection
statistics.  Invalid parameters and non-monotonic or non-finite timestamps
raise ``ValueError`` before any state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so a request retried exactly after ``retry_after_s``
# is allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request against a limiter."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def _check(self, timestamp: object) -> float:
        now = _require_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        return now


class TokenBucket(_MonotonicClock):
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._check(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_MonotonicClock):
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s`` from timestamp 0.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index = 0
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if index == self._window_index:
            return
        self._previous = self._current if index == self._window_index + 1 else 0.0
        self._current = 0.0
        self._window_index = index

    def _seconds_until_previous_fits(self, previous: float, budget: float) -> float:
        """Offset into a window at which ``previous`` weighted fits ``budget``."""
        if previous <= budget:
            return 0.0
        return self.window_s * (1.0 - budget / previous)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._check(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        self._roll(now)
        self._last = now

        window_start = self._window_index * self.window_s
        offset = now - window_start
        weight = 1.0 - offset / self.window_s
        estimate = self._previous * weight + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(now, True, 0.0, remaining)

        remaining = max(0.0, self.limit - estimate)
        budget = self.limit - cost - self._current
        if budget >= 0:
            # Fits within this window once the previous window decays enough.
            target = self._seconds_until_previous_fits(self._previous, budget)
            retry_after = target - offset
        else:
            # Must wait for the next window, where this window becomes previous.
            target = self._seconds_until_previous_fits(self._current, self.limit - cost)
            retry_after = (self.window_s - offset) + target
        return Decision(now, False, max(0.0, retry_after), remaining)


def _validate_trace(trace: Sequence[float]) -> tuple[float, ...]:
    timestamps = tuple(_require_timestamp(value) for value in trace)
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    return timestamps


def simulate(limiter: Limiter, trace: Sequence[float], cost: float = 1.0) -> SimulationReport:
    """Replay ``trace`` (request timestamps) against ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = _validate_trace(trace)
    _require_positive("cost", cost)
    decisions = tuple(limiter.request(timestamp, cost) for timestamp in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationReport(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
