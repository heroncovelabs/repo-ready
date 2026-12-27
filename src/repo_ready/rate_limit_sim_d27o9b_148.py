"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so that simulations are reproducible:

* ``TokenBucket`` -- refills ``rate_per_s`` tokens per second up to
  ``capacity``; each request consumes one token.
* ``SlidingWindowCounter`` -- approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the window
  ending at the request time.

``simulate`` replays a request trace against a limiter and returns
per-request decisions plus aggregate rejection statistics.  Invalid
parameters or non-monotonic timestamps raise ``ValueError`` before any state
is changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol

# Tolerance absorbing float rounding in refill arithmetic, e.g. 0.3 - 0.2.
_EPSILON = 1e-9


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


class Limiter(Protocol):
    def acquire(self, timestamp: float) -> Decision: ...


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


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 token")
        self._tokens = self.capacity
        self._last_ts: float | None = None

    def acquire(self, timestamp: float) -> Decision:
        ts = _require_timestamp(timestamp)
        if self._last_ts is not None:
            if ts < self._last_ts:
                raise ValueError(f"timestamp {ts} precedes previous timestamp {self._last_ts}")
            elapsed = ts - self._last_ts
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_ts = ts

        if self._tokens + _EPSILON >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0
        self._last_ts: float | None = None

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def acquire(self, timestamp: float) -> Decision:
        ts = _require_timestamp(timestamp)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError(f"timestamp {ts} precedes previous timestamp {self._last_ts}")
        self._last_ts = ts
        self._advance(ts)

        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        overlap = 1.0 - (ts - window_start) / self.window_s
        weighted = self._previous * overlap + self._current

        if weighted + 1.0 <= self.limit + _EPSILON:
            self._current += 1
            remaining = max(0.0, self.limit - (weighted + 1.0))
            return Decision(ts, True, 0.0, remaining)
        retry_after = self._retry_after(ts, window_start)
        return Decision(ts, False, retry_after, max(0.0, self.limit - weighted))

    def _retry_after(self, ts: float, window_start: float) -> float:
        """Earliest delay after which one more request would be admitted."""
        headroom = self.limit - 1 - self._current
        if headroom >= 0:
            # Wait for the previous window's weight to decay within this window.
            needed_fraction = 1.0 - headroom / self._previous
            return max(0.0, window_start + needed_fraction * self.window_s - ts)
        # Current window is full: wait for the next window, where this
        # window's count becomes the decaying previous count.
        next_start = window_start + self.window_s
        needed_fraction = max(0.0, 1.0 - (self.limit - 1) / self._current)
        return next_start + needed_fraction * self.window_s - ts


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` (non-decreasing) against ``limiter``."""
    trace = [_require_timestamp(ts) for ts in timestamps]
    for previous, current in zip(trace, trace[1:]):
        if current < previous:
            raise ValueError(f"trace is not monotonic: {current} follows {previous}")

    decisions = tuple(limiter.acquire(ts) for ts in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
    )
