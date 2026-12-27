"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (no
wall-clock access) and using only the Python standard library:

:class:`TokenBucket`
    Holds up to ``capacity`` tokens, refilled continuously at ``rate`` tokens
    per second.  Each request consumes one token.  A full bucket absorbs a
    burst of up to ``capacity`` requests.

:class:`SlidingWindowCounter`
    Keeps two fixed windows of ``window_s`` seconds.  The estimated load at
    time ``t`` is ``previous * (1 - f) + current`` where ``f`` is the elapsed
    fraction of the current window.  A request is admitted while the estimate
    plus one stays within ``limit``.

Precision
---------
Refill and window-fraction arithmetic is done in binary floats.  To keep
boundary decisions exact in spite of rounding (for example ten refills of
``0.1`` must yield one whole token, and a request retried after exactly
``retry_after_s`` must be admitted), comparisons allow a tolerance of a few
ulps of the timestamp magnitude.  A denied request always reports a strictly
positive ``retry_after_s``.

Traces
------
:func:`simulate` runs a limiter over a non-decreasing sequence of timestamps
and returns per-request :class:`Decision` records plus :class:`SimulationStats`.
Invalid parameters, non-finite timestamps, and non-monotonic traces raise
``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

__all__ = [
    "Decision",
    "SimulationStats",
    "SimulationResult",
    "TokenBucket",
    "SlidingWindowCounter",
    "simulate",
]

# Number of ulps of the timestamp magnitude treated as rounding noise.
_TOL_ULPS = 16.0


def _require_finite_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return number


def _require_timestamp(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _time_tol(t: float) -> float:
    """Rounding tolerance (seconds) for arithmetic around timestamp ``t``."""
    return _TOL_ULPS * math.ulp(max(1.0, abs(t)))


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for admitted requests and a strictly positive
    number of seconds for denied ones.  ``remaining`` is the capacity left after
    the decision (tokens for the bucket, estimated headroom for the window).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucket:
    """Token bucket with continuous refill driven by explicit timestamps."""

    def __init__(self, rate: float, capacity: float, start_time: float = 0.0) -> None:
        self.rate = _require_finite_positive("rate", rate)
        self.capacity = _require_finite_positive("capacity", capacity)
        if self.capacity < 1.0:
            raise ValueError(
                f"capacity must be at least 1 token to admit a request, got {capacity!r}"
            )
        self._last = _require_timestamp("start_time", start_time)
        self._tokens = self.capacity

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed request."""
        return self._tokens

    def try_acquire(self, timestamp: float) -> Decision:
        now = _require_timestamp("timestamp", timestamp)
        if now < self._last:
            raise ValueError(
                f"timestamps must be monotonic: {now!r} is before {self._last!r}"
            )
        tol = _time_tol(now)
        elapsed = now - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

        if self._tokens >= 1.0 - self.rate * tol:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)

        retry = max((1.0 - self._tokens) / self.rate, tol)
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float, start_time: float = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {type(limit).__name__}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _require_finite_positive("window_s", window_s)
        start = _require_timestamp("start_time", start_time)
        self._index = self._window_index(start)
        self._previous = 0
        self._current = 0
        self._last = start

    def _window_index(self, t: float) -> int:
        index = math.floor(t / self.window_s)
        # Treat a timestamp within rounding noise of the next boundary as
        # belonging to that boundary's window.
        if (index + 1) * self.window_s - t <= _time_tol(t):
            index += 1
        return index

    def _advance(self, now: float) -> float:
        """Roll windows forward to ``now``; return the elapsed window fraction."""
        index = self._window_index(now)
        if index == self._index + 1:
            self._previous, self._current = self._current, 0
        elif index > self._index + 1:
            self._previous, self._current = 0, 0
        self._index = index
        start = index * self.window_s
        fraction = (now - start) / self.window_s
        return min(1.0, max(0.0, fraction))

    def _estimate(self, fraction: float) -> float:
        return self._previous * (1.0 - fraction) + self._current

    def try_acquire(self, timestamp: float) -> Decision:
        now = _require_timestamp("timestamp", timestamp)
        if now < self._last:
            raise ValueError(
                f"timestamps must be monotonic: {now!r} is before {self._last!r}"
            )
        self._last = now
        tol = _time_tol(now)
        fraction = self._advance(now)
        tol_fraction = tol / self.window_s

        # Admit when previous * (1 - f) + current + 1 <= limit, within tolerance.
        if self._previous * (1.0 - fraction - tol_fraction) + self._current + 1 <= self.limit:
            self._current += 1
            remaining = self.limit - self._estimate(fraction)
            return Decision(now, True, 0.0, max(0.0, remaining))

        # Denied: find when the estimate will have dropped enough.
        slack = self.limit - 1 - self._current
        if self._previous > 0 and slack >= 0:
            # Admission succeeds once previous * (1 - f) <= slack in this window.
            target = (self._index + 1 - slack / self._previous) * self.window_s
        else:
            # Current window already holds >= limit requests. In the next window
            # it becomes the previous window: admission succeeds once
            # current * (1 - f') <= limit - 1.
            needed = 1.0 - (self.limit - 1) / self._current
            target = (self._index + 1 + needed) * self.window_s
        retry = max(target - now, tol)
        remaining = max(0.0, self.limit - self._estimate(fraction))
        return Decision(now, False, retry, remaining)


@dataclass(frozen=True)
class SimulationStats:
    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: List[Decision]
    stats: SimulationStats


def _validate_trace(timestamps: Iterable[float]) -> List[float]:
    trace: List[float] = []
    previous: Optional[float] = None
    for index, raw in enumerate(timestamps):
        value = _require_timestamp(f"timestamps[{index}]", raw)
        if previous is not None and value < previous:
            raise ValueError(
                f"trace must be monotonic: timestamps[{index}]={value!r} "
                f"is before {previous!r}"
            )
        trace.append(value)
        previous = value
    return trace


def simulate(limiter: "TokenBucket | SlidingWindowCounter", timestamps: Sequence[float]) -> SimulationResult:
    """Run ``limiter`` over a monotonic trace of request timestamps."""
    trace = _validate_trace(timestamps)
    decisions = [limiter.try_acquire(t) for t in trace]
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationResult(
        decisions=decisions,
        stats=SimulationStats(total=total, allowed=allowed, denied=denied, rejection_rate=rate),
    )
