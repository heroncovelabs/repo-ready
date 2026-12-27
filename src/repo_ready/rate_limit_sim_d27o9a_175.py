"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) so that simulations are reproducible and never consult a
wall clock:

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, so it absorbs bursts of up
  to ``capacity`` requests and then sustains ``rate_per_s``.
* :class:`SlidingWindowCounter` approximates a rolling window of ``window_s``
  seconds by weighting the previous fixed window's count by how much of it
  still overlaps the rolling window, and allows at most ``limit`` requests.

Each request yields a :class:`Decision` carrying the allow/deny verdict, the
seconds until an identical request would be allowed (``retry_after_s``) and
the remaining quota.  Denied requests consume nothing.  :func:`simulate` runs
a whole trace and aggregates rejection statistics.

Invalid parameters, non-finite timestamps and timestamps that go backwards
raise ``ValueError`` rather than silently allowing traffic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float comparisons so that e.g. 0.1 s at 10 tokens/s refills
# exactly one token despite binary rounding.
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
    """Token-bucket limiter that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be allowed")
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be allowed")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        window_start = self._window_index * self.window_s
        elapsed_fraction = (now - window_start) / self.window_s
        estimate = self._previous * (1.0 - elapsed_fraction) + self._current
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_at(window_start, cost) - now
        return Decision(now, False, max(0.0, retry_after), max(0.0, self.limit - estimate))

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_at(self, window_start: float, cost: float) -> float:
        """Earliest time an extra ``cost`` fits, assuming no other traffic."""
        headroom = self.limit - cost - self._current
        if headroom >= 0 and self._previous > 0:
            # The previous window's weight decays linearly within this window.
            fraction = 1.0 - headroom / self._previous
            if fraction < 1.0:
                return window_start + fraction * self.window_s
        # Wait for the next window, where today's count becomes the decaying one.
        next_start = window_start + self.window_s
        if self._current <= self.limit - cost:
            return next_start
        fraction = 1.0 - (self.limit - cost) / self._current
        return next_start + fraction * self.window_s


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Feed a non-decreasing trace of request ``timestamps`` through ``limiter``."""
    decisions: list[Decision] = []
    previous: float | None = None
    for raw in timestamps:
        now = _timestamp(raw)
        if previous is not None and now < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = now
        decisions.append(limiter.request(now, cost))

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
