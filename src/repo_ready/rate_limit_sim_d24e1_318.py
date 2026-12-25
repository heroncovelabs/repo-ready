"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations never read the
wall clock and replay identically:

* :class:`TokenBucket` refills continuously at ``rate_per_s`` up to
  ``capacity`` tokens; a request is allowed when enough tokens are present.
* :class:`SlidingWindowCounter` approximates a rolling window by weighting the
  previous fixed window's count by how much of it still overlaps the rolling
  window, plus the current fixed window's count.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request :class:`Decision` records plus aggregate rejection stats.
Invalid parameters and non-monotonic timestamps fail closed with
:class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so a retry at exactly ``t + retry_after_s``
# is admitted.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: ``remaining`` is quota left after the decision."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    if last is not None and value < last:
        raise ValueError("timestamps must be monotonically non-decreasing")
    return float(value)


class TokenBucket:
    """Token bucket starting full unless ``initial_tokens`` is given."""

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            self.tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            self.tokens = float(initial_tokens)
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        now = _timestamp(timestamp, self._last)
        if self._last is not None:
            elapsed = now - self._last
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self._last = now

        if self.tokens + _EPSILON >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(now, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Fixed windows are aligned to multiples of ``window_s`` from timestamp 0.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        now = _timestamp(timestamp, self._last)
        self._last = now
        self._roll(now)

        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        fraction = (now - window_start) / self.window_s
        estimate = self._previous * (1.0 - fraction) + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(now, True, 0.0, remaining)

        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now, window_start, cost), remaining)

    def _retry_after(self, now: float, window_start: float, cost: float) -> float:
        if self._current + cost <= self.limit:
            # Wait within this window for the previous window's weight to decay.
            needed = 1.0 - (self.limit - self._current - cost) / self._previous
            return max(0.0, window_start + needed * self.window_s - now)
        # Wait into the next window, where the current count becomes "previous".
        needed = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return window_start + self.window_s + needed * self.window_s - now


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace: list[float] = []
    for t in timestamps:
        trace.append(_timestamp(t, trace[-1] if trace else None))
    decisions = tuple(limiter.request(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
    )
