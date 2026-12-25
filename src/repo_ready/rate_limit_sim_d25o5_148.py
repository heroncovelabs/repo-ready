"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) supplied
by the caller; nothing here reads the wall clock, so a given trace always yields
the same decisions. Invalid parameters and non-monotonic timestamps fail closed
with ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol

# Tolerance for float comparisons so that exact refills (e.g. 10 x 0.1 s at
# 1 token/s) are not denied because of binary rounding.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions plus aggregate rejection stats for a trace."""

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
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


def _require_cost(cost: float, ceiling: float, ceiling_name: str) -> float:
    cost = _require_positive("cost", cost)
    if cost > ceiling + _EPS:
        raise ValueError(f"cost {cost!r} exceeds {ceiling_name} {ceiling!r} and can never be allowed")
    return cost


class TokenBucket:
    """Bucket of ``capacity`` tokens refilled continuously at ``rate_per_s``.

    The bucket starts full, so bursts of up to ``capacity`` are absorbed.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp)
        cost = _require_cost(cost, self.capacity, "capacity")
        if self._last is not None:
            if now < self._last:
                raise ValueError(f"timestamp {now!r} precedes previous timestamp {self._last!r}")
            self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate_per_s)
        self._last = now

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Approximate sliding window: ``limit`` requests per ``window_s`` seconds.

    Windows are aligned to multiples of ``window_s``. The estimated usage is
    ``previous_count * (1 - elapsed_fraction) + current_count``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None:
            self._window_index = index
        elif index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
        elif index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
        self._window_index = index

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_index is not None
        window_end = (self._window_index + 1) * self.window_s
        until_window_end = window_end - now
        if self._current + cost <= self.limit + _EPS:
            # Waiting for the previous window's weight to decay is enough.
            fraction = 1.0 - (self.limit - self._current - cost) / self._previous
            window_start = self._window_index * self.window_s
            return max(0.0, window_start + fraction * self.window_s - now)
        # The current window becomes the previous one; wait for it to decay.
        fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return until_window_end + fraction * self.window_s

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp)
        cost = _require_cost(cost, self.limit, "limit")
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now!r} precedes previous timestamp {self._last!r}")
        self._last = now
        self._advance(now)
        assert self._window_index is not None

        elapsed = now - self._window_index * self.window_s
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        estimate = self._previous * weight + self._current
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(now, False, self._retry_after(now, cost), max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationReport:
    """Replay a trace of request timestamps through ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = [_require_timestamp(t) for t in timestamps]
    for previous, current in zip(trace, trace[1:]):
        if current < previous:
            raise ValueError(f"trace is not monotonic: {current!r} follows {previous!r}")

    decisions = tuple(limiter.request(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationReport(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
