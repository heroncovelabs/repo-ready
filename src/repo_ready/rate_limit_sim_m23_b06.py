"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
they never read a clock, so replaying the same trace always yields the same
decisions.  :func:`simulate` runs a request trace through a limiter and returns
per-request :class:`Decision` records plus aggregate rejection statistics.

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, up to ``capacity``.
* :class:`SlidingWindowCounter` allows ``limit`` units per ``window_s``.  It
  keeps counts for the current and previous fixed windows (aligned to
  multiples of ``window_s``) and estimates usage as
  ``previous * (1 - elapsed_fraction) + current``.

Invalid parameters, non-finite or decreasing timestamps and costs larger than
the limiter can ever grant raise :class:`ValueError` before any state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float drift so that retrying exactly at ``retry_after_s`` is
# granted even when the refill arithmetic lands a hair below the cost.
_EPS = 1e-9


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied ones it is
    the wait after which the same request would be allowed, assuming no other
    traffic.  ``remaining`` is the capacity left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self.last: float | None = None

    def check(self, timestamp: float) -> float:
        ts = _require_timestamp(timestamp)
        if self.last is not None and ts < self.last:
            raise ValueError(
                f"timestamps must be non-decreasing: {ts!r} < {self.last!r}"
            )
        return ts


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._clock = _MonotonicClock()

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = self._clock.check(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")

        if self._clock.last is not None:
            elapsed = ts - self._clock.last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._clock.last = ts

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._clock = _MonotonicClock()

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = self._clock.check(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        self._clock.last = ts

        index = math.floor(ts / self.window_s)
        self._advance(index)
        window_start = index * self.window_s
        fraction = min(1.0, max(0.0, (ts - window_start) / self.window_s))
        estimate = self._previous * (1.0 - fraction) + self._current

        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(ts, True, 0.0, remaining)
        retry_after = self._retry_at(window_start, cost) - ts
        return Decision(ts, False, max(0.0, retry_after), max(0.0, self.limit - estimate))

    def _advance(self, index: int) -> None:
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_at(self, window_start: float, cost: float) -> float:
        """Earliest time the estimate leaves room for ``cost``, absent other traffic."""
        if self._previous > 0:
            needed = 1.0 - (self.limit - self._current - cost) / self._previous
            if needed < 1.0:
                return window_start + needed * self.window_s
        # Only once the current window becomes the previous one can it decay.
        next_start = window_start + self.window_s
        needed = 1.0 - (self.limit - cost) / self._current if self._current > 0 else 0.0
        return next_start + max(0.0, needed) * self.window_s


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def simulate(
    limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0
) -> SimulationReport:
    """Run every request in ``timestamps`` through ``limiter``.

    The whole trace is validated (finite, non-decreasing) before the limiter
    is touched, so an invalid trace leaves the limiter state unchanged.
    """
    trace = tuple(_require_timestamp(ts) for ts in timestamps)
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError(f"trace must be non-decreasing: {later!r} < {earlier!r}")
    _require_positive("cost", cost)

    decisions = tuple(limiter.request(ts, cost) for ts in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationReport(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
