"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller; nothing reads the wall clock and only the standard
library is used:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills at
  ``rate_per_s`` tokens per second. Each request costs one token.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  seconds. It keeps counts for two fixed windows and estimates the current
  load as ``previous * overlap + current``, where ``overlap`` is the share of
  the previous window that still lies inside the sliding window.

Every decision reports whether the request was admitted, how long a denied
caller should wait (``retry_after_s``, always positive for a denial and ``0.0``
for an admission), and how much allowance remains.  :func:`simulate` replays a
whole trace of timestamps and aggregates rejection statistics.

Float timestamps are not exact, so admission compares against a small slack
derived from the spacing of representable timestamps at the current magnitude.
A request that returns exactly ``retry_after_s`` later is therefore admitted,
and refills of 0.1 summing to one whole token are not lost to rounding.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationResult",
    "SimulationStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

_ABS_SLACK = 1e-9
_ULP_FACTOR = 8.0
_MIN_RETRY_S = math.ulp(0.0)  # smallest positive float; denials never report 0.0


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts over a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection stats."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


def _finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive_float(name: str, value: object) -> float:
    result = _finite_float(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _timestamp(value: object) -> float:
    return _finite_float("timestamp", value)


def _slack(rate: float, now: float) -> float:
    """Tolerance (in units of the limited quantity) for float timestamp error."""
    return _ABS_SLACK + _ULP_FACTOR * rate * math.ulp(abs(now))


class TokenBucket:
    """Token bucket starting full, refilling continuously at ``rate_per_s``.

    ``capacity`` must be at least 1 so that a request can ever be admitted.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self._rate = _positive_float("rate_per_s", rate_per_s)
        self._capacity = _positive_float("capacity", capacity)
        if self._capacity < 1.0:
            raise ValueError(
                f"capacity must be at least 1 token, got {capacity!r}"
            )
        self._tokens = self._capacity
        self._last: float | None = None

    @property
    def rate_per_s(self) -> float:
        return self._rate

    @property
    def capacity(self) -> float:
        return self._capacity

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def try_acquire(self, now: float) -> Decision:
        """Attempt to take one token at timestamp ``now``."""
        now = _timestamp(now)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be monotonic: {now!r} < {self._last!r}"
            )
        if self._last is None:
            self._last = now
        else:
            elapsed = now - self._last
            self._tokens = min(
                self._capacity, self._tokens + self._rate * elapsed
            )
            self._last = now

        if self._tokens + _slack(self._rate, now) >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)

        deficit = 1.0 - self._tokens
        retry = max(deficit / self._rate, _MIN_RETRY_S)
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Fixed windows of length ``window_s`` are aligned to multiples of
    ``window_s``.  At time ``t`` in window ``k`` with fraction ``x`` elapsed,
    the estimated load is ``previous * (1 - x) + current``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self._limit = limit
        self._window = _positive_float("window_s", window_s)
        self._index: int | None = None
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return self._window

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def try_acquire(self, now: float) -> Decision:
        """Attempt to admit one request at timestamp ``now``."""
        now = _timestamp(now)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be monotonic: {now!r} < {self._last!r}"
            )
        self._last = now

        window = self._window
        index = math.floor(now / window)
        if self._index is None:
            self._index = index
        elif index == self._index + 1:
            self._previous = self._current
            self._current = 0
            self._index = index
        elif index > self._index + 1:
            self._previous = 0
            self._current = 0
            self._index = index

        start = self._index * window
        fraction = min(1.0, max(0.0, (now - start) / window))
        load = self._previous * (1.0 - fraction) + self._current
        slack = _slack(self._limit / window, now)
        budget = self._limit - 1

        if load <= budget + slack:
            self._current += 1
            load += 1.0
            return Decision(
                now, True, 0.0, max(0.0, self._limit - load)
            )

        ready = self._time_ready(now, start, budget)
        retry = max(ready - now, _MIN_RETRY_S)
        return Decision(now, False, retry, max(0.0, self._limit - load))

    def _time_ready(self, now: float, start: float, budget: float) -> float:
        """Earliest time at which the load estimate is at most ``budget``.

        Assumes no further admissions.  The estimate is continuous and
        non-increasing, so this is the first point where a new request fits.
        """
        window = self._window
        previous = self._previous
        current = self._current
        if previous > 0 and current <= budget:
            fraction = 1.0 - (budget - current) / previous
            return start + max(fraction, 0.0) * window
        # Current window cannot drop low enough; wait for the next window,
        # where the previous count is ``current`` and decays to zero.
        if budget <= 0:
            return start + 2.0 * window
        fraction = min(1.0, max(0.0, 1.0 - budget / current))
        return start + window + fraction * window


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
) -> SimulationResult:
    """Replay a bursty trace of request timestamps through ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.  Timestamps must be finite and
    non-decreasing, and not earlier than the limiter's last timestamp.
    """
    trace = [_timestamp(t) for t in timestamps]
    previous = limiter.last_timestamp
    for value in trace:
        if previous is not None and value < previous:
            raise ValueError(
                f"timestamps must be monotonic: {value!r} < {previous!r}"
            )
        previous = value

    decisions = tuple(limiter.try_acquire(value) for value in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rejection_rate = denied / total if total else 0.0
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=rejection_rate,
    )
    return SimulationResult(decisions=decisions, stats=stats)
