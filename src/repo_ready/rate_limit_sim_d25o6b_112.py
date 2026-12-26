"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps in
seconds (no wall-clock calls), so a trace always produces the same decisions:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills at
  ``rate_per_s`` tokens per second.  Each request consumes one token, so a
  full bucket absorbs a burst of ``capacity`` requests.
* :class:`SlidingWindowCounter` allows at most ``limit`` requests per
  ``window_s`` seconds, estimating the rolling count as the current fixed
  window's count plus the previous window's count weighted by how much of it
  still overlaps the sliding window.

:func:`simulate` replays a trace of timestamps through a limiter and returns
per-request decisions (allowed, ``retry_after_s``, remaining quota) together
with aggregate rejection statistics.  Invalid parameters, non-finite
timestamps and timestamps that go backwards raise :class:`ValueError` before
any state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding in refill and window-weight arithmetic.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 for allowed requests, otherwise the minimum wait
    until the same request would be allowed.  ``remaining`` is the quota left
    after this request was decided.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Result of :func:`simulate`."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    @property
    def last_timestamp(self) -> float | None: ...

    def request(self, timestamp: float) -> Decision: ...


def _require_positive(value: object, name: str) -> float:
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


def _check_monotonic(timestamp: float, last: float | None) -> None:
    if last is not None and timestamp < last:
        raise ValueError("timestamps must be non-decreasing")


class TokenBucket:
    """Token bucket starting full with ``capacity`` tokens."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive(rate_per_s, "rate_per_s")
        self.capacity = _require_positive(capacity, "capacity")
        if self.capacity < 1:
            raise ValueError("capacity must allow at least one request")
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def request(self, timestamp: float) -> Decision:
        ts = _require_timestamp(timestamp)
        _check_monotonic(ts, self._last)
        if self._last is not None:
            refill = (ts - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = ts

        if self._tokens + _EPSILON >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _require_positive(window_s, "window_s")
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index - self._window_index >= 2:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float) -> float:
        room = self.limit - 1 - self._current
        if room >= 0:
            # The previous window's weight decays until the request fits.
            fits_at = self.window_s * (1.0 - room / self._previous)
            return max(0.0, fits_at - elapsed)
        # The current window is full: wait for it to become the previous one
        # and decay enough to leave room for one request.
        decay = self.window_s * (1.0 - (self.limit - 1) / self._current)
        return (self.window_s - elapsed) + decay

    def request(self, timestamp: float) -> Decision:
        ts = _require_timestamp(timestamp)
        _check_monotonic(ts, self._last)
        self._advance(ts)
        self._last = ts

        elapsed = ts - self._window_index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            remaining = max(0.0, self.limit - (estimate + 1))
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, self._retry_after(elapsed), remaining)


def simulate(limiter: Limiter, timestamps: Sequence[float]) -> SimulationReport:
    """Replay ``timestamps`` through ``limiter`` and summarise the decisions.

    The whole trace is validated before the limiter is touched, so a bad trace
    leaves the limiter's state unchanged.
    """
    trace = [_require_timestamp(ts) for ts in timestamps]
    last = limiter.last_timestamp
    for ts in trace:
        _check_monotonic(ts, last)
        last = ts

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
