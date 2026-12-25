"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps in
seconds (no wall-clock calls), so a trace always produces the same decisions:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``.  A request is allowed when enough tokens are
  available; bursts up to ``capacity`` are absorbed immediately.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current window's count.

:func:`simulate` replays a trace of timestamps against a limiter and returns
per-request decisions with ``retry_after_s`` and remaining quota, plus
aggregate rejection statistics.  Invalid parameters and non-monotonic
timestamps fail closed with :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absolute tolerance absorbing float error, so a request retried exactly at
# ``timestamp + retry_after_s`` is allowed.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate outcome of a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: SimulationStats


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("timestamp must be a non-negative finite number")
    return number


class _Limiter:
    """Shared timestamp and cost validation."""

    _limit: float

    def __init__(self) -> None:
        self._last_t: float | None = None

    def _advance_clock(self, t: object) -> float:
        now = _timestamp(t)
        if self._last_t is not None and now < self._last_t:
            raise ValueError("timestamps must be non-decreasing")
        self._last_t = now
        return now

    def _check_cost(self, cost: object) -> float:
        amount = _positive("cost", cost)
        if amount > self._limit:
            raise ValueError("cost must not exceed the limiter capacity")
        return amount

    def acquire(self, t: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket of ``capacity`` tokens refilled at ``rate_per_s``.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        super().__init__()
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._limit = self.capacity
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            self._tokens = float(initial_tokens)

    def acquire(self, t: float, cost: float = 1.0) -> Decision:
        amount = self._check_cost(cost)
        previous = self._last_t
        now = self._advance_clock(t)
        if previous is not None:
            self._tokens = min(self.capacity, self._tokens + (now - previous) * self.rate_per_s)
        if self._tokens + _EPS >= amount:
            self._tokens = max(0.0, self._tokens - amount)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (amount - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Windows are aligned to multiples of ``window_s``.  The estimated usage at
    time ``t`` is ``previous * (1 - elapsed / window_s) + current`` where
    ``elapsed`` is the time since the current window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._limit = self.limit
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        start = self._window_index * self.window_s
        overlap = 1.0 - (now - start) / self.window_s
        return self._previous * overlap + self._current

    def acquire(self, t: float, cost: float = 1.0) -> Decision:
        amount = self._check_cost(cost)
        now = self._advance_clock(t)
        self._roll(now)
        used = self._estimate(now)
        if used + amount <= self.limit + _EPS:
            self._current += amount
            return Decision(now, True, 0.0, max(0.0, self.limit - used - amount))
        return Decision(now, False, self._retry_after(now, amount), max(0.0, self.limit - used))

    def _retry_after(self, now: float, amount: float) -> float:
        start = self._window_index * self.window_s
        room = self.limit - self._current - amount
        if room >= 0:
            # Fits in this window once enough of the previous window decays.
            fraction = 1.0 - room / self._previous
            ready_at = start + fraction * self.window_s
        else:
            # Wait for the next window, where the current count becomes previous.
            fraction = max(0.0, 1.0 - (self.limit - amount) / self._current)
            ready_at = start + self.window_s + fraction * self.window_s
        return max(0.0, ready_at - now)


def simulate(limiter: _Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``trace`` timestamps against ``limiter``.

    Timestamps must be non-decreasing; equal timestamps model a burst.  The
    whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = [_timestamp(t) for t in trace]
    if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("trace timestamps must be non-decreasing")
    decisions = tuple(limiter.acquire(t, cost) for t in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)
