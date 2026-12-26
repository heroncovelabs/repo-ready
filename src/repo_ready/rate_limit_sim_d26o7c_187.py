"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds) passed
by the caller; nothing here reads the wall clock, so replaying the same trace
always yields the same decisions.  :func:`simulate` runs a request trace through
a limiter and returns per-request decisions plus aggregate rejection stats.

Invalid parameters and non-monotonic or non-finite timestamps fail closed with
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance for float rounding so that retrying exactly ``retry_after_s`` later
# is admitted even when the refill arithmetic lands a hair below the target.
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
    """Per-request decisions and aggregate stats for a simulated trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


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


class _Limiter:
    """Shared timestamp bookkeeping: timestamps must be non-decreasing."""

    def __init__(self) -> None:
        self._last_t: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last_t

    def _check_time(self, t: float) -> float:
        t = _require_timestamp(t)
        if self._last_t is not None and t < self._last_t:
            raise ValueError("timestamps must be non-decreasing")
        return t

    def _check_cost(self, cost: float, limit: float) -> float:
        cost = _require_positive("cost", cost)
        if cost > limit:
            raise ValueError("cost must not exceed the limiter capacity")
        return cost

    def request(self, t: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        super().__init__()
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            tokens = initial_tokens
            if isinstance(tokens, bool) or not isinstance(tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not math.isfinite(tokens) or not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = float(tokens)

    def request(self, t: float, cost: float = 1.0) -> Decision:
        t = self._check_time(t)
        cost = self._check_cost(cost, self.capacity)
        if self._last_t is not None:
            elapsed = t - self._last_t
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_t = t

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Windows are aligned to multiples of ``window_s``.  The usage estimate is the
    current window's count plus the previous window's count weighted by the
    fraction of the sliding window that still overlaps it.  Only admitted
    requests are counted.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, t: float) -> float:
        """Advance windows to ``t`` and return the elapsed time within the window."""
        index = math.floor(t / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index
        return t - index * self.window_s

    def _estimate(self, elapsed: float) -> float:
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def request(self, t: float, cost: float = 1.0) -> Decision:
        t = self._check_time(t)
        cost = self._check_cost(cost, self.limit)
        self._last_t = t
        elapsed = self._roll(t)
        estimate = self._estimate(elapsed)

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(t, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(t, False, self._retry_after(elapsed, cost), remaining)

    def _retry_after(self, elapsed: float, cost: float) -> float:
        window = self.window_s
        headroom = self.limit - cost
        if self._current <= headroom:
            # The previous window's weight decays enough within this window.
            wait = window * (1.0 - (headroom - self._current) / self._previous) - elapsed
            return max(0.0, wait)
        # Wait for the next window, where the current count becomes "previous".
        decay = window * (1.0 - headroom / self._current)
        return (window - elapsed) + decay


def simulate(limiter: _Limiter, trace: Iterable[float]) -> SimulationResult:
    """Run unit-cost requests at each timestamp of ``trace`` through ``limiter``.

    The whole trace is validated (finite, non-decreasing, and not earlier than
    the limiter's last timestamp) before any request is applied.
    """
    timestamps = [_require_timestamp(t) for t in trace]
    previous = limiter.last_timestamp
    for t in timestamps:
        if previous is not None and t < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = t

    decisions = tuple(limiter.request(t) for t in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    return SimulationResult(decisions, total, allowed, rejected, rate)
