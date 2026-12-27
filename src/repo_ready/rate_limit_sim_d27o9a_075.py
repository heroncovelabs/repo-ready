"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never read a clock:

- ``TokenBucket``: holds up to ``capacity`` tokens and refills continuously at
  ``rate_per_s``. It starts full, so a burst of up to ``capacity`` requests is
  absorbed at once.
- ``SlidingWindowCounter``: allows ``limit`` requests per ``window_s``. Windows
  are aligned to multiples of ``window_s``; the request count is estimated as
  the previous window's count weighted by its remaining overlap plus the
  current window's count.

``simulate`` replays a trace of timestamps through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

All invalid input (non-positive rates or capacities, non-finite numbers,
timestamps that go backwards) raises ``ValueError`` before any state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol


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
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp, self._last)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")

        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens >= cost:
            self._tokens -= cost
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` requests per ``window_s``."""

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

    def _seconds_until_fits(
        self, previous: float, current: float, cost: float, elapsed: float
    ) -> float:
        """Smallest in-window offset >= ``elapsed`` at which ``cost`` fits, or ``inf``."""
        headroom = self.limit - current - cost
        if headroom < 0:
            return math.inf
        if previous <= headroom:
            return elapsed
        return max(elapsed, self.window_s * (1.0 - headroom / previous))

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp, self._last)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        self._last = now
        self._advance(now)

        window_start = self._window_index * self.window_s
        elapsed = now - window_start
        weight = 1.0 - elapsed / self.window_s
        estimate = self._previous * weight + self._current

        if estimate + cost <= self.limit:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))

        offset = self._seconds_until_fits(self._previous, self._current, cost, elapsed)
        if math.isinf(offset):
            # Cannot fit in this window: the current count becomes the previous one.
            offset = self.window_s + self._seconds_until_fits(self._current, 0.0, cost, 0.0)
        retry_after = window_start + offset - now
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, trace: Iterable[float]) -> SimulationResult:
    """Replay ``trace`` timestamps (cost 1 each) through ``limiter``.

    The whole trace is validated up front, so a non-monotonic or non-finite
    timestamp raises ``ValueError`` before any request reaches the limiter.
    """
    timestamps: list[float] = []
    last: float | None = None
    for value in trace:
        last = _require_timestamp(value, last)
        timestamps.append(last)

    decisions = tuple(limiter.request(t) for t in timestamps)
    allowed = sum(1 for d in decisions if d.allowed)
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
