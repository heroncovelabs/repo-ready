"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller; no wall-clock calls are made:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and admits a request when at least one token is available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by its remaining overlap with the sliding
  window and admitting a request while the estimate stays within ``limit``.

Every request costs one unit.  :func:`simulate_trace` replays a trace of
timestamps against a limiter and reports per-request decisions together with
aggregate rejection statistics.  Invalid parameters and non-monotonic or
non-finite timestamps fail closed with :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so that waiting exactly ``retry_after_s``
# is always enough for the next request to be admitted.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for admitted requests; for rejected ones it is
    the wait after which a request would be admitted, assuming no other
    traffic.  ``remaining`` is the capacity left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Result of :func:`simulate_trace`."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def allow(self, timestamp: float) -> Decision: ...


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


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _require_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket starting full; refills continuously at ``rate_per_s``.

    ``capacity`` must be at least one token, otherwise no request could ever
    be admitted.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._tokens = self.capacity
        self._refilled_at: float | None = None
        self._clock = _MonotonicClock()

    def allow(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        if self._refilled_at is not None:
            elapsed = now - self._refilled_at
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._refilled_at = now

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned to multiples of ``window_s``.

    The estimated count at time ``t`` is ``previous * (1 - elapsed / window_s)
    + current`` where ``elapsed`` is the time since the current window began.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._window_start: float | None = None
        self._previous = 0
        self._current = 0
        self._clock = _MonotonicClock()

    def _roll(self, now: float) -> None:
        start = math.floor(now / self.window_s) * self.window_s
        if self._window_start is None or start == self._window_start:
            self._window_start = start
            return
        if start - self._window_start < 2 * self.window_s - _EPSILON:
            self._previous = self._current
        else:
            self._previous = 0
        self._current = 0
        self._window_start = start

    def _estimate(self, now: float) -> float:
        assert self._window_start is not None
        weight = 1 - (now - self._window_start) / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, now: float) -> float:
        assert self._window_start is not None
        # Solve ``previous * (1 - f) + current + 1 <= limit`` for the window
        # fraction ``f``; if the current window alone is full, solve the same
        # inequality in the next window where ``current`` becomes ``previous``.
        if self._current + 1 <= self.limit:
            fraction = 1 - (self.limit - self._current - 1) / self._previous
            target = self._window_start + fraction * self.window_s
        else:
            fraction = 1 - (self.limit - 1) / self._current
            target = self._window_start + (1 + fraction) * self.window_s
        return max(0.0, target - now)

    def allow(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        self._roll(now)
        estimate = self._estimate(now)
        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            remaining = max(0.0, self.limit - (estimate + 1))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now), remaining)


def simulate_trace(limiter: Limiter, timestamps: Sequence[float]) -> SimulationReport:
    """Replay ``timestamps`` against ``limiter`` and aggregate the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    clock = _MonotonicClock()
    for timestamp in timestamps:
        clock.advance(timestamp)

    decisions = tuple(limiter.allow(timestamp) for timestamp in timestamps)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationReport(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
