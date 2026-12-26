"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds);
no wall-clock is ever read:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate_per_s`` tokens per second.  Each request consumes one token.
  A bucket that starts full absorbs a burst of ``capacity`` requests.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  seconds using two fixed windows.  The estimate for a request at time ``t``
  is ``previous * overlap + current`` where ``previous`` and ``current`` are the
  admitted counts of the previous and current fixed windows and ``overlap`` is
  the share of the previous window that still lies inside the trailing window.

Every decision carries ``retry_after_s``: ``0.0`` when allowed, otherwise the
number of seconds until a request at the same quota state would be admitted.
Denied requests always get a strictly positive ``retry_after_s``.

Floating-point tolerance
------------------------
Refill arithmetic is done in floats, so a request returning exactly
``retry_after_s`` later can miss the threshold by the last digit (for example
``10 * 0.1 == 0.9999999999999999``).  Comparisons therefore allow a small
tolerance: a fixed ``1e-9`` in quota units plus a term proportional to the
spacing of representable floats at the current timestamp, so the tolerance
grows with large timestamps where rounding error is larger.

Traces
------
:func:`simulate_trace` replays a non-decreasing sequence of request timestamps
through a limiter and returns per-request decisions and aggregate rejection
statistics.  Only the Python standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationReport",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]

_QUOTA_TOLERANCE = 1e-9
_TIME_ULPS = 2.0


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


def _timestamp(name: str, value: object) -> float:
    result = _finite_float(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return result


def _time_tolerance(now: float) -> float:
    """Tolerance in seconds covering float rounding of ``now + offset``."""
    return _TIME_ULPS * math.ulp(now)


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after the decision: tokens for a
    :class:`TokenBucket`, ``limit - estimate`` (floored at 0) for a
    :class:`SlidingWindowCounter`.
    """

    time_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucket:
    """Token bucket with continuous refill, driven by explicit timestamps."""

    def __init__(self, rate_per_s: float, capacity: float, start_s: float = 0.0) -> None:
        self.rate_per_s = _positive_float("rate_per_s", rate_per_s)
        self.capacity = _positive_float("capacity", capacity)
        if self.capacity < 1.0:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        self._last = _timestamp("start_s", start_s)
        self._tokens = self.capacity

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed request."""
        return self._tokens

    def try_request(self, now_s: float) -> Decision:
        """Process one request at ``now_s`` and consume a token if available."""
        now = _timestamp("now_s", now_s)
        if now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last!r}"
            )
        elapsed = now - self._last
        tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        tolerance = _QUOTA_TOLERANCE + self.rate_per_s * _time_tolerance(now)
        if tokens >= 1.0 - tolerance:
            self._tokens = max(0.0, tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)

        self._tokens = tokens
        retry_after = (1.0 - tokens) / self.rate_per_s
        return Decision(now, False, retry_after, tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter built from two fixed windows."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive_float("window_s", window_s)
        self._index = 0
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def _window_index(self, now: float) -> int:
        ratio = now / self.window_s
        nearest = round(ratio)
        if abs(ratio - nearest) <= _QUOTA_TOLERANCE * max(1.0, abs(ratio)):
            return int(nearest)
        return math.floor(ratio)

    def _roll(self, now: float) -> None:
        index = self._window_index(now)
        if index > self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index

    def _offset(self, now: float) -> float:
        """Seconds elapsed into the current fixed window, clamped to [0, window)."""
        return min(max(0.0, now - self._index * self.window_s), self.window_s)

    def _estimate(self, now: float) -> float:
        overlap = (self.window_s - self._offset(now)) / self.window_s
        return self._previous * overlap + self._current

    def try_request(self, now_s: float) -> Decision:
        """Process one request at ``now_s`` and admit it if the estimate allows."""
        now = _timestamp("now_s", now_s)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last!r}"
            )
        self._last = now
        self._roll(now)

        estimate = self._estimate(now)
        tolerance = _QUOTA_TOLERANCE + (self._previous / self.window_s) * _time_tolerance(now)
        if estimate + 1.0 <= self.limit + tolerance:
            self._current += 1
            remaining = max(0.0, self.limit - self._estimate(now))
            return Decision(now, True, 0.0, remaining)

        retry_after = self._retry_after(now)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, now: float) -> float:
        """Seconds until the estimate first admits a request, assuming no admits."""
        window = self.window_s
        offset = self._offset(now)
        limit_room = self.limit - 1 - self._current  # allowed previous-window load

        # Same window: previous contribution must decay below ``limit_room``.
        if self._previous > 0 and limit_room >= 0:
            share = limit_room / self._previous
            if share < 1.0:
                return max(0.0, window * (1.0 - share) - offset)

        # Next window: previous becomes the current count, current resets to 0.
        if self._current <= self.limit - 1:
            wait_into_next = 0.0
        else:
            wait_into_next = window * (1.0 - (self.limit - 1) / self._current)
        return (window - offset) + wait_into_next


class RejectionStats:
    """Aggregate counts for a simulated trace."""

    __slots__ = ("total", "allowed", "denied")

    def __init__(self, total: int, allowed: int, denied: int) -> None:
        self.total = total
        self.allowed = allowed
        self.denied = denied

    @property
    def rejection_rate(self) -> float:
        return self.denied / self.total if self.total else 0.0

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RejectionStats):
            return NotImplemented
        return (self.total, self.allowed, self.denied) == (
            other.total,
            other.allowed,
            other.denied,
        )

    def __repr__(self) -> str:
        return (
            f"RejectionStats(total={self.total}, allowed={self.allowed}, "
            f"denied={self.denied})"
        )


@dataclass(frozen=True)
class SimulationReport:
    decisions: tuple[Decision, ...]
    stats: RejectionStats


class _Limiter(Protocol):
    def try_request(self, now_s: float) -> Decision: ...


def simulate_trace(limiter: _Limiter, timestamps: Iterable[float]) -> SimulationReport:
    """Replay request timestamps through ``limiter`` and aggregate the outcome.

    Timestamps must be finite, non-negative and non-decreasing; a violation
    raises :class:`ValueError` before any later request is processed.
    """
    decisions: list[Decision] = []
    previous: float | None = None
    for raw in timestamps:
        now = _timestamp("timestamp", raw)
        if previous is not None and now < previous:
            raise ValueError(f"trace must be non-decreasing: {now!r} < {previous!r}")
        previous = now
        decisions.append(limiter.try_request(now))
    allowed = sum(1 for d in decisions if d.allowed)
    stats = RejectionStats(len(decisions), allowed, len(decisions) - allowed)
    return SimulationReport(tuple(decisions), stats)
