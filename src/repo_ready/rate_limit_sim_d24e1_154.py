"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds); they
never read the wall clock, so replaying the same trace always yields the same
decisions.  Every request costs exactly one unit of quota.

``TokenBucket`` starts full, refills continuously at ``refill_rate_per_s`` and
holds at most ``capacity`` tokens, so it absorbs bursts up to ``capacity``.

``SlidingWindowCounter`` approximates a rolling window of ``window_s`` seconds
by weighting the previous fixed window's count by the fraction of it that still
overlaps the rolling window (windows are aligned to multiples of ``window_s``).

``simulate`` replays a trace of timestamps through a limiter and returns the
per-request decisions plus aggregate rejection statistics.  Invalid parameters
and non-monotonic or non-finite timestamps fail closed with ``ValueError``
before any request is admitted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Tolerance for float comparisons so that retrying exactly ``retry_after_s``
# later is admitted despite rounding in the refill/decay arithmetic.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: ``remaining`` is quota left after the decision."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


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
    """Tracks the last timestamp seen and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _require_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens, refilled continuously."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 token")
        self.refill_rate_per_s = _require_positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def request(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        if self._last_refill is not None:
            refill = (now - self._last_refill) * self.refill_rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_refill = now

        if self._tokens + EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after_s = (1 - self._tokens) / self.refill_rate_per_s
        return Decision(now, False, retry_after_s, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting about ``limit`` requests per window."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous_count = 0
        self._current_count = 0

    def _roll(self, now: float) -> float:
        """Move to the window containing ``now``; return the offset into it."""
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            if index == self._window_index + 1:
                self._previous_count = self._current_count
            else:
                self._previous_count = 0
            self._current_count = 0
        self._window_index = index
        return now - index * self.window_s

    def _estimate(self, elapsed: float) -> float:
        overlap = 1 - elapsed / self.window_s
        return self._previous_count * overlap + self._current_count

    def _retry_after(self, elapsed: float) -> float:
        # Admission requires estimate <= limit - 1.  If the current window's own
        # count leaves room, wait for the previous window's weight to decay
        # enough; otherwise wait into the next window, where the current count
        # becomes the decaying previous count.
        headroom = self.limit - 1
        if self._current_count <= headroom:
            spare = headroom - self._current_count
            needed = self.window_s * (1 - spare / self._previous_count)
            return needed - elapsed
        needed = self.window_s * (1 - headroom / self._current_count)
        return (self.window_s - elapsed) + needed

    def request(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        elapsed = self._roll(now)
        estimate = self._estimate(elapsed)
        if estimate + 1 <= self.limit + EPSILON:
            self._current_count += 1
            remaining = max(0.0, self.limit - self._estimate(elapsed))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, max(0.0, self._retry_after(elapsed)), remaining)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Sequence[float]
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the outcome.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = [_require_timestamp(t) for t in timestamps]
    if any(later < earlier for earlier, later in zip(trace, trace[1:])):
        raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.request(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
