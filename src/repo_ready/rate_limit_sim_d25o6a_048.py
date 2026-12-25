"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never read
the wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``.  Bursts up to ``capacity`` are absorbed.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window, then adding the current window's count.  Windows are
  aligned to multiples of ``window_s`` starting at timestamp ``0``.

Each ``acquire`` returns a :class:`Decision` with the allow/deny outcome,
``retry_after_s`` (the wait until the same request would be allowed, ``0``
when allowed) and the remaining quota.  :func:`simulate` replays a whole
trace and aggregates rejection statistics.

Invalid parameters, non-finite or decreasing timestamps, and costs that can
never be satisfied fail closed with :class:`ValueError` before any limiter
state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float rounding so that waiting exactly ``retry_after_s`` is
# always enough for the request to be allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request against a limiter."""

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
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


class RateLimiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("timestamp must be a non-negative finite number")
    return float(value)


class TokenBucket:
    """Token bucket refilling continuously at ``rate_per_s`` up to ``capacity``.

    The bucket starts full at the first observed timestamp.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last_ts: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be allowed")
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("timestamps must be non-decreasing")

        if self._last_ts is not None:
            elapsed = ts - self._last_ts
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_ts = ts

        if self._tokens + _EPSILON >= cost:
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
        self._last_ts: float | None = None

    def _advance(self, ts: float) -> float:
        """Roll windows forward to ``ts``; return the window start."""
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index
        return index * self.window_s

    def _estimate(self, ts: float, window_start: float) -> float:
        overlap = 1.0 - (ts - window_start) / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, ts: float, window_start: float, cost: float) -> float:
        if self._current + cost <= self.limit + _EPSILON:
            # Allowed later in this window once the previous window decays.
            fraction = 1.0 - (self.limit - self._current - cost) / self._previous
            return window_start + fraction * self.window_s - ts
        # Must wait for the next window, where the current count decays.
        fraction = 1.0 - (self.limit - cost) / self._current
        return window_start + (1.0 + fraction) * self.window_s - ts

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be allowed")
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("timestamps must be non-decreasing")
        self._last_ts = ts

        window_start = self._advance(ts)
        estimate = self._estimate(ts, window_start)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(ts, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = max(0.0, self._retry_after(ts, window_start, cost))
        return Decision(ts, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: RateLimiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and aggregate the outcomes.

    The whole trace is validated before any request is applied, so an
    invalid trace leaves the limiter untouched.
    """
    trace = [_require_timestamp(ts) for ts in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    _require_positive("cost", cost)

    decisions = tuple(limiter.acquire(ts, cost) for ts in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    stats = SimulationStats(
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)
