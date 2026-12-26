"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations are reproducible
and never consult the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per allowed request, absorbing bursts
  up to the bucket size.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, and allows at most ``limit`` units per ``window_s`` seconds.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` instead of silently allowing traffic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding in refill arithmetic (e.g. 10 * 0.1 tokens).
_EPS = 1e-9

TraceItem = float | tuple[float, float]


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the minimum wait after which the same request would be allowed,
    assuming no other traffic.  ``remaining`` is the quota left after the
    decision (tokens for a bucket, units for a sliding window).
    """

    timestamp: float
    cost: float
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
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and could never be allowed")
        if self._last is not None:
            if ts < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = ts - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = ts

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned to multiples of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and could never be allowed")
        if self._last is not None and ts < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = ts
        self._advance(ts)

        start = self._window_index * self.window_s
        weight = 1.0 - (ts - start) / self.window_s
        estimate = self._current + self._previous * weight

        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(ts, cost, True, 0.0, remaining)
        return Decision(
            ts, cost, False, self._retry_after(ts, start, cost), max(0.0, self.limit - estimate)
        )

    def _retry_after(self, ts: float, start: float, cost: float) -> float:
        budget = self.limit - cost
        if self._current > budget:
            # Blocked by the current window alone: wait until it becomes the
            # previous window and its weight decays enough.
            offset = self.window_s * (1.0 - budget / self._current)
            return max(0.0, start + self.window_s + offset - ts)
        # Blocked by the previous window's weight decaying within this window.
        offset = self.window_s * (1.0 - (budget - self._current) / self._previous)
        return max(0.0, start + offset - ts)


def simulate(limiter: Limiter, trace: Iterable[TraceItem]) -> SimulationResult:
    """Replay ``trace`` through ``limiter``.

    Each trace item is a timestamp (cost 1) or a ``(timestamp, cost)`` pair.
    Timestamps must be non-decreasing; violations raise ``ValueError``.
    """
    decisions: list[Decision] = []
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("trace pairs must be (timestamp, cost)")
            ts, cost = item
        else:
            ts, cost = item, 1.0
        ts = _timestamp(ts)
        if decisions and ts < decisions[-1].timestamp:
            raise ValueError("trace timestamps must be non-decreasing")
        decisions.append(limiter.request(ts, cost))

    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
