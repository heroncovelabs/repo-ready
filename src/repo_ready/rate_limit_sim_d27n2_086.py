"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds); nothing here reads the wall clock:

:class:`TokenBucket`
    Holds up to ``capacity`` tokens and refills continuously at
    ``rate_per_s`` tokens per second.  The bucket starts full at the first
    request.  Each request costs one token.  A denied request reports
    ``retry_after_s = (1 - tokens) / rate_per_s``.

:class:`SlidingWindowCounter`
    Counts requests in fixed windows of ``window_s`` seconds aligned to
    ``floor(t / window_s)`` and estimates the rolling count as::

        estimate = previous_count * (window_s - elapsed) / window_s + current_count

    where ``elapsed`` is the time since the current window started.  A
    request is admitted when ``estimate + 1 <= limit``.  A denied request
    reports the shortest wait after which the estimate admits it.

:func:`simulate` replays a trace of timestamps through a limiter and returns
one :class:`Decision` per request plus aggregate rejection stats.

Invalid parameters (non-positive rates, capacities below one request,
non-finite numbers) and timestamps that go backwards raise
:class:`ValueError`; a trace is fully validated before any request is
processed.  Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so waiting exactly ``retry_after_s`` is admitted.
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
    """Per-request decisions and aggregate rejection stats for a trace."""

    decisions: tuple[Decision, ...]
    total_requests: int
    allowed_count: int
    rejected_count: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float) -> Decision: ...


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _require_positive(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


class TokenBucket:
    """Token-bucket limiter with continuous refill."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError(f"capacity must hold at least one request, got {capacity!r}")
        self._tokens = self.capacity
        self._last_timestamp: float | None = None

    def request(self, timestamp: float) -> Decision:
        now = _require_number("timestamp", timestamp)
        if self._last_timestamp is not None:
            if now < self._last_timestamp:
                raise ValueError(
                    f"timestamp {now} precedes previous timestamp {self._last_timestamp}"
                )
            refill = (now - self._last_timestamp) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_timestamp = now

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter weighting the previous fixed window."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous_count = 0
        self._current_count = 0
        self._last_timestamp: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            if index == self._window_index + 1:
                self._previous_count = self._current_count
            else:
                self._previous_count = 0
            self._current_count = 0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = (self.window_s - elapsed) / self.window_s
        return self._previous_count * weight + self._current_count

    def _retry_after(self, elapsed: float) -> float:
        available = self.limit - 1
        window = self.window_s
        until_next_window = window - elapsed
        if self._current_count <= available:
            # Wait until the previous window's weight decays enough.
            slack = available - self._current_count
            wait = until_next_window - slack * window / self._previous_count
            return max(0.0, wait)
        # The current window alone is too full: it becomes the previous window
        # at the next boundary and must then decay below the limit.
        into_next = window - available * window / self._current_count
        return until_next_window + into_next

    def request(self, timestamp: float) -> Decision:
        now = _require_number("timestamp", timestamp)
        if self._last_timestamp is not None and now < self._last_timestamp:
            raise ValueError(f"timestamp {now} precedes previous timestamp {self._last_timestamp}")
        self._last_timestamp = now
        self._advance(now)

        elapsed = now - self._window_index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + 1 <= self.limit + _EPSILON:
            self._current_count += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1))
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(elapsed), remaining)


def _validate_trace(timestamps: Iterable[float]) -> list[float]:
    trace = [_require_number("timestamp", value) for value in timestamps]
    for previous, current in zip(trace, trace[1:]):
        if current < previous:
            raise ValueError(f"trace is not monotonic: {current} follows {previous}")
    return trace


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` (mutating its state)."""
    trace = _validate_trace(timestamps)
    decisions = tuple(limiter.request(timestamp) for timestamp in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total_requests=len(decisions),
        allowed_count=allowed,
        rejected_count=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
