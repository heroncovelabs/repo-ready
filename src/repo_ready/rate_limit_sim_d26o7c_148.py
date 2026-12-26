"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills at
  ``refill_rate_per_s``.  It starts full, so bursts up to ``capacity`` are
  absorbed immediately.
* :class:`SlidingWindowCounter` approximates a rolling window of ``window_s``
  seconds by weighting the previous fixed window's count by how much of it
  still overlaps the rolling window.  Fixed windows are aligned to multiples
  of ``window_s``.

Each request yields a :class:`Decision` with the allow/deny outcome, the
seconds to wait before an identical request would succeed (``retry_after_s``)
and the remaining quota.  :func:`simulate` replays a whole trace and adds
aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real

# Tolerance absorbing float rounding in refill arithmetic, so a request made
# exactly ``retry_after_s`` later is not denied by a sub-nanotoken shortfall.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_consecutive_rejections: int


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("timestamp must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    return number


class _Limiter:
    """Shared timestamp and cost validation."""

    _max_cost: float

    def __init__(self) -> None:
        self._last_t: float | None = None

    def _check(self, t: object, cost: object) -> tuple[float, float]:
        now = _timestamp(t)
        if self._last_t is not None and now < self._last_t:
            raise ValueError("timestamps must be non-decreasing")
        amount = _positive("cost", cost)
        if amount > self._max_cost:
            raise ValueError("cost exceeds limiter capacity and can never be allowed")
        self._last_t = now
        return now, amount

    def acquire(self, t: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket that starts full and refills continuously."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        super().__init__()
        self.capacity = _positive("capacity", capacity)
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        self._max_cost = self.capacity
        self._tokens = self.capacity

    def acquire(self, t: float, cost: float = 1.0) -> Decision:
        previous_t = self._last_t
        now, amount = self._check(t, cost)
        if previous_t is not None:
            refill = (now - previous_t) * self.refill_rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        if self._tokens + _EPS >= amount:
            self._tokens = max(0.0, self._tokens - amount)
            return Decision(now, True, 0.0, self._tokens)
        retry = (amount - self._tokens) / self.refill_rate_per_s
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._max_cost = self.limit
        self._index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, now: float) -> int:
        index = math.floor(now / self.window_s)
        if self._index is not None and index != self._index:
            self._previous = self._current if index == self._index + 1 else 0.0
            self._current = 0.0
        self._index = index
        return index

    def acquire(self, t: float, cost: float = 1.0) -> Decision:
        now, amount = self._check(t, cost)
        index = self._roll(now)
        window_start = index * self.window_s
        overlap = 1.0 - (now - window_start) / self.window_s
        estimate = self._previous * overlap + self._current
        if estimate + amount <= self.limit + _EPS:
            self._current += amount
            remaining = max(0.0, self.limit - estimate - amount)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now, window_start, amount), remaining)

    def _retry_after(self, now: float, window_start: float, amount: float) -> float:
        headroom = self.limit - self._current - amount
        if headroom >= 0:
            # The previous window's weight must decay within this window.
            fraction = 1.0 - headroom / self._previous
            return max(0.0, window_start + fraction * self.window_s - now)
        # Wait for the next window, where the current count becomes the
        # decaying previous count.
        fraction = max(0.0, 1.0 - (self.limit - amount) / self._current)
        return window_start + (1.0 + fraction) * self.window_s - now


def simulate(limiter: _Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` timestamps against ``limiter`` and summarise rejections.

    The whole trace is validated before any request is applied, so a
    non-monotonic or non-finite timestamp raises ``ValueError`` without
    mutating the limiter.
    """
    timestamps = [_timestamp(t) for t in trace]
    if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("trace timestamps must be non-decreasing")
    _positive("cost", cost)

    decisions = tuple(limiter.acquire(t, cost) for t in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    longest = streak = 0
    for decision in decisions:
        streak = 0 if decision.allowed else streak + 1
        longest = max(longest, streak)
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_consecutive_rejections=longest,
    )
