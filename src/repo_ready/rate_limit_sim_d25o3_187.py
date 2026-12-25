"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller -- nothing here reads a clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills at
  ``rate_per_s``; each request spends one token, so bursts up to ``capacity``
  are absorbed and the long-run rate is capped at ``rate_per_s``.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``.
  Windows are aligned to multiples of ``window_s``; the request count of the
  previous window is weighted by how much of it still overlaps the sliding
  window ending at the current timestamp.

Each call to ``request(now)`` returns a :class:`Decision` with the verdict,
``retry_after_s`` (how long to wait before the next request would be allowed,
assuming no other traffic) and the remaining quota.  :func:`simulate` replays a
whole trace and aggregates rejection statistics in a :class:`SimulationReport`.

Invalid parameters and timestamps that are non-finite or go backwards raise
:class:`ValueError` before any limiter state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float rounding in refill arithmetic, e.g. (0.3 - 0.2) * 10.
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
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, now: float) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


class _MonotonicClock:
    """Rejects timestamps that move backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, now: float) -> float:
        now = _require_timestamp(now)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamp {now!r} is earlier than previous timestamp {self._last!r}"
            )
        self._last = now
        return now


class TokenBucket:
    """Token bucket starting full with ``capacity`` tokens."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity!r}")
        self._tokens = self.capacity
        self._last: float | None = None
        self._clock = _MonotonicClock()

    def request(self, now: float) -> Decision:
        now = self._clock.advance(now)
        if self._last is not None:
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now

        if self._tokens + _EPS >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0
        self._clock = _MonotonicClock()

    def _roll(self, now: float) -> int:
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            gap = index - self._window_index
            self._previous = self._current if gap == 1 else 0
            self._current = 0
        self._window_index = index
        return index

    def request(self, now: float) -> Decision:
        now = self._clock.advance(now)
        index = self._roll(now)
        window_start = index * self.window_s
        overlap = 1 - (now - window_start) / self.window_s
        estimate = self._previous * overlap + self._current

        if estimate + 1 <= self.limit + _EPS:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1))

        if self._current + 1 <= self.limit:
            # Wait in this window until the previous window's weight decays enough.
            fraction = 1 - (self.limit - self._current - 1) / self._previous
            allowed_at = window_start + fraction * self.window_s
        else:
            # Wait into the next window, where the current count becomes "previous".
            fraction = 1 - (self.limit - 1) / self._current
            allowed_at = window_start + (1 + fraction) * self.window_s
        retry_after = max(0.0, allowed_at - now)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationReport:
    """Replay request ``timestamps`` (non-decreasing) through ``limiter``."""
    trace = [_require_timestamp(ts) for ts in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later!r} follows {earlier!r}")

    decisions = tuple(limiter.request(ts) for ts in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationReport(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
