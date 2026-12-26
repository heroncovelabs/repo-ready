"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds) that
the caller supplies, so a request trace always produces the same decisions and
no wall clock is ever consulted.  ``simulate`` replays a trace of request
timestamps against a limiter and returns per-request decisions (allowed flag,
``retry_after_s`` and remaining quota) together with aggregate rejection stats.

Invalid parameters fail closed: non-positive or non-finite rates, capacities,
limits, windows or costs, and timestamps that are non-finite or go backwards,
raise ``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Tolerance absorbing float rounding in refill arithmetic, so that e.g. ten
# seconds at 0.1 tokens/s refills exactly one token.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate statistics over a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate stats for a trace."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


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
    """Shared timestamp bookkeeping for the limiters."""

    def __init__(self) -> None:
        self._last_timestamp: float | None = None

    def _check_timestamp(self, timestamp: float) -> float:
        timestamp = _require_timestamp(timestamp)
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("timestamps must be non-decreasing")
        return timestamp

    def _check_cost(self, cost: float, ceiling: float) -> float:
        cost = _require_positive("cost", cost)
        if cost > ceiling:
            raise ValueError("cost exceeds limiter capacity and can never be allowed")
        return cost

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket refilling ``rate`` tokens per second up to ``capacity``.

    The bucket starts full unless ``initial_tokens`` is given.  A request is
    allowed when at least ``cost`` tokens are available; otherwise
    ``retry_after_s`` is the time until enough tokens will have refilled.
    """

    def __init__(self, rate: float, capacity: float, initial_tokens: float | None = None) -> None:
        super().__init__()
        self.rate = _require_positive("rate", rate)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not math.isfinite(initial_tokens) or not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            self._tokens = float(initial_tokens)

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = self._check_timestamp(timestamp)
        cost = self._check_cost(cost, self.capacity)
        if self._last_timestamp is not None:
            elapsed = timestamp - self._last_timestamp
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last_timestamp = timestamp

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Windows are aligned to multiples of ``window_s``.  The usage estimate is
    the current window's count plus the previous window's count weighted by
    the fraction of the previous window still inside the sliding window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is not None and index != self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0.0
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = self._check_timestamp(timestamp)
        cost = self._check_cost(cost, self.limit)
        self._roll(timestamp)
        self._last_timestamp = timestamp

        window_start = self._window_index * self.window_s
        elapsed = timestamp - window_start
        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(timestamp, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(timestamp, False, self._retry_after(timestamp, window_start, cost), remaining)

    def _retry_after(self, timestamp: float, window_start: float, cost: float) -> float:
        # Earliest time t' with previous * (1 - e'/window) + current + cost <= limit.
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # previous > 0 here, otherwise the request would have been allowed.
            offset = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, window_start + offset - timestamp)
        # Must wait for the next window, where the current count becomes the
        # weighted previous count and the new current count is zero.
        headroom = self.limit - cost
        offset = 0.0
        if self._current > headroom:
            offset = self.window_s * (1.0 - headroom / self._current)
        return window_start + self.window_s + offset - timestamp


def simulate(limiter: _Limiter, timestamps: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and collect decisions and stats.

    The whole trace is validated before the limiter is touched: every
    timestamp must be finite and the sequence non-decreasing (and not earlier
    than the limiter's last observed timestamp), otherwise ``ValueError``.
    """
    trace = [_require_timestamp(t) for t in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    if trace:
        limiter._check_timestamp(trace[0])
    _require_positive("cost", cost)

    decisions = tuple(limiter.allow(t, cost) for t in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    stats = SimulationStats(
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)
