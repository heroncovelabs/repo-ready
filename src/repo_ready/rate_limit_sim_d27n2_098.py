"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

All time is explicit: callers pass float timestamps in seconds. Nothing reads
the wall clock, and only the standard library is used.

Float precision: admission checks use a small tolerance so that a request
returning exactly ``retry_after_s`` later is admitted, even when the float
arithmetic on large timestamps or awkward rates (0.3, 1.1, ...) misses by the
last digit. Denied requests always report a strictly positive retry_after_s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]

# Absolute slack (in tokens or requests) absorbing float rounding noise.
_ABS_EPS = 1e-9
# Multiplier on the ulp of a timestamp used as the time-resolution tolerance.
_ULP_FACTOR = 16.0


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    time_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts over a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: RejectionStats


class Limiter(Protocol):
    def try_acquire(self, now_s: float) -> Decision: ...

    def validate_time(self, now_s: float) -> None: ...


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return result


def _time_tolerance(now: float) -> float:
    """Smallest time difference distinguishable at the magnitude of ``now``."""
    return _ULP_FACTOR * math.ulp(max(abs(now), 1.0))


def _check_time(now: float, last: float) -> float:
    now = _finite(now, "timestamp")
    if now < last:
        raise ValueError(
            f"timestamps must be non-decreasing: {now!r} is before {last!r}"
        )
    return now


class TokenBucket:
    """Token bucket: refills at ``rate_per_s`` up to ``capacity`` tokens.

    The bucket starts full at ``start_s``. Each admitted request consumes one
    token. A denied request reports how long until one whole token exists.
    """

    def __init__(self, rate_per_s: float, capacity: float, start_s: float = 0.0):
        self.rate = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        self._last = _finite(start_s, "start_s")
        self._tokens = self.capacity

    def validate_time(self, now_s: float) -> None:
        _check_time(now_s, self._last)

    def _refill(self, now: float) -> None:
        elapsed = now - self._last
        tokens = min(self.capacity, self._tokens + self.rate * elapsed)
        nearest = round(tokens)
        if abs(tokens - nearest) <= _ABS_EPS:
            tokens = float(nearest)
        self._tokens = max(0.0, tokens)
        self._last = now

    def try_acquire(self, now_s: float) -> Decision:
        now = _check_time(now_s, self._last)
        self._refill(now)
        tol = _time_tolerance(now)
        if self._tokens >= 1.0 - _ABS_EPS - self.rate * tol:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)
        retry = max((1.0 - self._tokens) / self.rate, tol)
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows of ``window_s`` seconds.

    Weighted count at time t is ``prev * (1 - f) + curr`` where ``prev`` and
    ``curr`` are the admitted counts in the previous and current fixed windows
    and ``f`` is the elapsed fraction of the current window. A request is
    admitted while the weighted count plus one stays within ``limit``.
    """

    def __init__(self, limit: int, window_s: float, start_s: float = 0.0):
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an int, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit!r}")
        self.limit = limit
        self.window = _positive(window_s, "window_s")
        start = _finite(start_s, "start_s")
        self._last = start
        self._index = math.floor(start / self.window)
        self._prev = 0
        self._curr = 0

    def validate_time(self, now_s: float) -> None:
        _check_time(now_s, self._last)

    def _advance(self, now: float) -> float:
        """Roll windows forward to ``now``; return the elapsed fraction f."""
        index = math.floor(now / self.window)
        if index > self._index:
            self._prev = self._curr if index == self._index + 1 else 0
            self._curr = 0
            self._index = index
        self._last = now
        frac = (now - index * self.window) / self.window
        return min(max(frac, 0.0), 1.0)

    def _admit_time(self, frac: float) -> float:
        """Earliest absolute time at which a request would be admitted."""
        index = self._index
        need = self.limit - 1 - self._curr
        if need >= 0:
            if self._prev == 0:
                return (index + frac) * self.window
            g = 1.0 - need / self._prev
            return (index + max(g, frac)) * self.window
        # Current window alone already holds too much; wait for the next one,
        # where the current count becomes the previous count.
        g = 1.0 - (self.limit - 1) / self._curr
        return (index + 1 + g) * self.window

    def try_acquire(self, now_s: float) -> Decision:
        now = _check_time(now_s, self._last)
        frac = self._advance(now)
        tol = _time_tolerance(now)
        weighted = self._prev * (1.0 - frac) + self._curr
        slack = _ABS_EPS + self._prev * tol / self.window
        if weighted + 1.0 <= self.limit + slack:
            self._curr += 1
            used = self._prev * (1.0 - frac) + self._curr
            return Decision(now, True, 0.0, max(0.0, self.limit - used))
        retry = max(self._admit_time(frac) - now, tol)
        return Decision(now, False, retry, max(0.0, self.limit - weighted))


def simulate_trace(
    limiter: Limiter, timestamps: Iterable[float]
) -> SimulationResult:
    """Run a burst trace through ``limiter`` and collect decisions and stats.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    times: Sequence[float] = tuple(timestamps)
    last = -math.inf
    for raw in times:
        now = _finite(raw, "timestamp")
        if now < last:
            raise ValueError(
                f"trace timestamps must be non-decreasing: {now!r} after {last!r}"
            )
        limiter.validate_time(now)
        last = now

    decisions = tuple(limiter.try_acquire(t) for t in times)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    stats = RejectionStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
    )
    return SimulationResult(decisions=decisions, stats=stats)
