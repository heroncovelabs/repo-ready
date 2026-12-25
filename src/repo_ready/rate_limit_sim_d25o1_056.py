"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never read the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and absorbs bursts of up to ``capacity`` requests.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window ending at the current timestamp.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
:class:`ValueError` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float comparisons so that, e.g., ten refills of 0.1 tokens
# are treated as one whole token.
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


class Limiter(Protocol):
    def check(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token bucket starting full with ``capacity`` tokens."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last_ts: float | None = None

    def check(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last_ts is not None:
            if ts < self._last_ts:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = ts - self._last_ts
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_ts = ts

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter allowing ``limit`` units per ``window_s`` seconds.

    Fixed windows are aligned to multiples of ``window_s`` from timestamp 0.
    The estimated usage at time ``t`` is
    ``previous * (1 - elapsed / window_s) + current``, where ``elapsed`` is
    the time since the current fixed window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last_ts: float | None = None

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is not None:
            gap = index - self._window_index
            if gap == 1:
                self._previous, self._current = self._current, 0.0
            elif gap > 1:
                self._previous, self._current = 0.0, 0.0
        self._window_index = index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Within the current window the previous count's weight decays
        # linearly; find when the estimate first leaves room for ``cost``.
        room = self.limit - self._current - cost
        if room >= 0 and self._previous > 0:
            needed = self.window_s * (1.0 - room / self._previous)
            if needed < self.window_s:
                return max(0.0, needed - elapsed)
        # Otherwise wait for the next window, where the current count
        # becomes the decaying previous count.
        to_next = self.window_s - elapsed
        fraction = 0.0
        if self._current > 0:
            fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return to_next + self.window_s * fraction

    def check(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("timestamps must be non-decreasing")
        self._last_ts = ts
        self._advance(ts)

        elapsed = ts - self._window_index * self.window_s
        weight = 1.0 - elapsed / self.window_s
        estimate = self._previous * weight + self._current
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, self._retry_after(elapsed, cost), remaining)


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` (non-decreasing timestamps) through ``limiter``.

    The whole trace is validated before any request is applied so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = [_require_timestamp(ts) for ts in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    _require_positive("cost", cost)

    decisions = tuple(limiter.check(ts, cost) for ts in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
