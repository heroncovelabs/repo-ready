"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
nothing here reads the wall clock, so a trace always replays identically.

* :class:`TokenBucket` starts full at the first observed timestamp and refills
  continuously at ``rate_per_s`` up to ``capacity``.
* :class:`SlidingWindowCounter` keeps per-window counts for fixed windows of
  ``window_s`` seconds and estimates the rolling count as
  ``previous * (1 - elapsed_fraction) + current``.

:func:`simulate` replays a request trace through a limiter and returns one
:class:`Decision` per request plus aggregate rejection statistics.  Invalid
parameters and non-monotonic timestamps raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding when comparing token or request counts.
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
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _require_timestamp(value: float, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    if last is not None and value < last:
        raise ValueError(f"timestamps must be non-decreasing: {value!r} < {last!r}")
    return float(value)


class TokenBucket:
    """Token bucket holding at most ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        now = _require_timestamp(timestamp, self._last)
        if self._last is not None:
            refilled = self._tokens + (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        now = _require_timestamp(timestamp, self._last)
        self._last = now
        self._advance(now)

        window_start = self._window_index * self.window_s
        fraction = min(1.0, max(0.0, (now - window_start) / self.window_s))
        estimate = self._previous * (1.0 - fraction) + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        retry_after = self._retry_after(now, window_start, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, now: float, window_start: float, cost: float) -> float:
        """Seconds until the weighted estimate leaves room for ``cost``."""
        if self._current + cost <= self.limit:
            # Room appears within this window once the previous window decays.
            needed = 1.0 - (self.limit - cost - self._current) / self._previous
            ready_at = window_start + needed * self.window_s
        else:
            # Only the next window can help; the current count becomes "previous".
            needed = 1.0 - (self.limit - cost) / self._current
            ready_at = window_start + (1.0 + needed) * self.window_s
        return max(0.0, ready_at - now)


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and aggregate the decisions.

    The whole trace is validated before any request reaches the limiter, so an
    invalid trace leaves the limiter state untouched.
    """
    trace: list[float] = []
    for timestamp in timestamps:
        trace.append(_require_timestamp(timestamp, trace[-1] if trace else None))
    decisions = tuple(limiter.request(timestamp, cost) for timestamp in trace)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
