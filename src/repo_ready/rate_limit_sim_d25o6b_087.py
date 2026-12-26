"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) supplied
by the caller; no wall clock is ever read, so identical traces always produce
identical decisions.  Every request costs one unit.

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, capped at ``capacity``.
* :class:`SlidingWindowCounter` allows at most ``limit`` requests per
  ``window_s``, estimating the sliding count as the current fixed window's
  count plus the previous window's count weighted by how much of it still
  overlaps the sliding window.

Only allowed requests consume quota.  Invalid parameters, non-finite
timestamps and timestamps that go backwards raise :class:`ValueError` instead
of being admitted.  :func:`simulate` replays a whole trace and returns the
per-request decisions together with aggregate rejection statistics.  Only the
standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "Decision",
    "Limiter",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance absorbing float rounding in refill arithmetic, e.g. ``(0.3 - 0.2) * 10``.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests, otherwise the shortest
    wait after which the same request would be allowed (assuming no other
    traffic).  ``remaining`` is the quota left after this decision.
    """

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
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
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
    """Token bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp, self._last)
        if self._last is not None:
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now
        if self._tokens + _EPS >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s`` seconds."""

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
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1 - elapsed / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float) -> float:
        headroom = self.limit - self._current - 1
        if headroom >= 0:
            # The previous window's weight decays enough within this window.
            wait = self.window_s * (1 - headroom / self._previous) - elapsed
        else:
            # Wait for the next window, where the current count becomes the
            # decaying previous count.
            into_next = self.window_s * (1 - (self.limit - 1) / self._current)
            wait = (self.window_s - elapsed) + into_next
        return max(0.0, wait)

    def request(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp, self._last)
        self._last = now
        self._advance(now)
        elapsed = now - self._window_index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + 1 <= self.limit + _EPS:
            self._current += 1
            remaining = max(0.0, self.limit - self._estimate(elapsed))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(elapsed), remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and aggregate the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace raises :class:`ValueError` without mutating the limiter.
    """
    trace: list[float] = []
    last: float | None = None
    for value in timestamps:
        last = _require_timestamp(value, last)
        trace.append(last)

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
