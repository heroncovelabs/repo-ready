"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds); they
never consult a wall clock, so replaying the same trace always yields the same
decisions.  Each request produces a :class:`Decision` with the allow/deny
outcome, the ``retry_after_s`` delay after which an identical request would be
admitted (``0.0`` when allowed) and the quota ``remaining`` after the decision.

``simulate`` replays a whole trace of timestamps against a limiter and adds
aggregate rejection statistics.  Invalid parameters and non-monotonic or
non-finite timestamps fail closed with :class:`ValueError` before any state is
changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so e.g. ten refills of 0.1 tokens make a whole token.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request against a limiter."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions for a trace plus aggregate rejection stats."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Bucket of ``capacity`` tokens refilled continuously at ``rate_per_s``.

    The bucket starts full, so a burst of up to ``capacity`` requests is
    absorbed at once.  Each request consumes one token.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 token")
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + EPSILON >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Approximate sliding window over fixed windows aligned to ``window_s``.

    The estimated count at time ``t`` is the current window's count plus the
    previous window's count weighted by the fraction of the sliding window
    that still overlaps it.  A request is allowed when admitting it keeps the
    estimate within ``limit``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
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

    def _estimate(self, elapsed_in_window: float) -> float:
        weight = 1.0 - elapsed_in_window / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed_in_window: float) -> float:
        headroom = self.limit - 1 - self._current
        if headroom >= 0:
            # The previous window's weight decays enough within this window.
            target = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, target - elapsed_in_window)
        # The current window is full: wait for it to become the previous one.
        until_next = self.window_s - elapsed_in_window
        target = self.window_s * (1.0 - (self.limit - 1) / self._current)
        return until_next + target

    def request(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        elapsed = now - self._window_index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + 1 <= self.limit + EPSILON:
            self._current += 1
            remaining = max(0.0, self.limit - (estimate + 1))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(elapsed), remaining)


def simulate(limiter: Limiter, timestamps: Sequence[float]) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and aggregate the outcomes.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = [_timestamp(t) for t in timestamps]
    if any(later < earlier for earlier, later in zip(trace, trace[1:])):
        raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.request(t) for t in trace)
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
