"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; each request spends one token, so bursts up to ``capacity``
  are absorbed and the long-run throughput is bounded by the refill rate.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current fixed window's count.

Both limiters are driven purely by explicit float timestamps (seconds) supplied
by the caller; they never read the wall clock, so a trace always produces the
same decisions.  Invalid parameters and non-monotonic timestamps raise
:class:`ValueError` instead of silently allowing traffic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, Union

# Absorbs float rounding so e.g. 10 tokens/s over 0.1 s refills a whole token.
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
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float, last: Union[float, None]) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    if last is not None and value < last:
        raise ValueError("timestamps must be non-decreasing")
    return float(value)


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must allow at least one request")
        self._tokens = self.capacity
        self._last: Union[float, None] = None

    @property
    def tokens(self) -> float:
        return self._tokens

    def request(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp, self._last)
        if self._last is not None:
            refilled = self._tokens + (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last = now

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned to multiples of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        if self.limit < 1:
            raise ValueError("limit must allow at least one request")
        self._window_index: Union[int, None] = None
        self._current = 0
        self._previous = 0
        self._last: Union[float, None] = None

    def _advance(self, now: float) -> int:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index
        return index

    def _estimate(self, now: float, window_start: float) -> float:
        overlap = 1 - (now - window_start) / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, now: float, window_start: float) -> float:
        # Within the current window only the previous window's weight decays.
        budget = self.limit - self._current - 1
        if budget >= 0 and self._previous > 0:
            elapsed = self.window_s * (1 - budget / self._previous)
            return max(0.0, window_start + elapsed - now)
        # Otherwise wait for the next window, where the current count decays.
        next_start = window_start + self.window_s
        elapsed = self.window_s * (1 - (self.limit - 1) / self._current)
        return next_start + max(0.0, elapsed) - now

    def request(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp, self._last)
        self._last = now
        window_start = self._advance(now) * self.window_s

        estimate = self._estimate(now, window_start)
        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            remaining = max(0.0, self.limit - estimate - 1)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now, window_start), remaining)


def simulate(limiter: Limiter, trace: Iterable[float]) -> SimulationResult:
    """Run ``trace`` through ``limiter`` and summarise the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps: list[float] = []
    last = None
    for value in trace:
        last = _require_timestamp(value, last)
        timestamps.append(last)

    decisions = tuple(limiter.request(t) for t in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
