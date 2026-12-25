"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds); no
wall-clock calls are made, so simulations are fully reproducible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol

# Tolerance absorbing float rounding when comparing token/request counts.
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
    def try_acquire(self, timestamp: float) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def _require_timestamp(value: float, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"timestamp must be finite and non-negative, got {value!r}")
    if last is not None and value < last:
        raise ValueError(f"timestamps must be non-decreasing: {value!r} < {last!r}")
    return float(value)


class TokenBucket:
    """Token bucket that starts full and refills continuously at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp, self._last)
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPS >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    The request rate is estimated as the current fixed window's count plus the
    previous window's count weighted by how much of it still overlaps the
    sliding window ending at the request timestamp.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float) -> float:
        # Wait within the current window for the previous window's weight to decay.
        headroom = self.limit - self._current - 1
        if headroom >= 0:
            # headroom >= 0 with a denial implies previous > 0.
            target = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, target - elapsed)
        # Current window is full: wait for the next window, where the current
        # count becomes the decaying previous count.
        until_next = self.window_s - elapsed
        decay = self.window_s * (1.0 - (self.limit - 1) / self._current)
        return until_next + max(0.0, decay)

    def try_acquire(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp, self._last)
        self._last = now
        self._advance(now)
        elapsed = now - self._window_index * self.window_s

        if self._estimate(elapsed) + 1.0 <= self.limit + _EPS:
            self._current += 1
            remaining = max(0.0, self.limit - self._estimate(elapsed))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - self._estimate(elapsed))
        return Decision(now, False, self._retry_after(elapsed), remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay a request trace through ``limiter`` and aggregate the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = list(timestamps)
    last: float | None = None
    for value in trace:
        last = _require_timestamp(value, last)

    decisions = tuple(limiter.try_acquire(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
