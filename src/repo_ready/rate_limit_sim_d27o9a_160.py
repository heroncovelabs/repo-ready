"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations never consult the
wall clock and always replay identically:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``; each request spends one token, so bursts up
  to ``capacity`` are absorbed and the sustained rate is ``rate_per_s``.
* :class:`SlidingWindowCounter` keeps request counts for the current and the
  previous fixed window and estimates the rolling count as
  ``previous * (1 - elapsed / window_s) + current``; a request is allowed
  while that estimate stays within ``limit``.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns the per-request decisions together with aggregate rejection stats.
Invalid parameters and non-monotonic or non-finite timestamps raise
``ValueError`` before any limiter state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float drift so that e.g. ten refills of 0.1 token
# count as one whole token and retrying exactly at retry_after_s succeeds.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests, otherwise the minimum
    wait until an identical request would be allowed (assuming no other
    traffic).  ``remaining`` is the request capacity left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total_requests: int
    allowed_count: int
    rejected_count: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float) -> Decision: ...


def _positive_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _MonotonicClock:
    """Rejects timestamps that move backwards relative to the last request."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: object) -> float:
        t = _timestamp(timestamp)
        if self._last is not None and t < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = t
        return t


class TokenBucket:
    """Token bucket starting full with ``capacity`` tokens."""

    def __init__(self, rate_per_s: float, capacity: int) -> None:
        self.rate_per_s = _positive_finite("rate_per_s", rate_per_s)
        self.capacity = _positive_int("capacity", capacity)
        self._tokens = float(self.capacity)
        self._last_refill: float | None = None
        self._clock = _MonotonicClock()

    def request(self, timestamp: float) -> Decision:
        t = self._clock.advance(timestamp)
        if self._last_refill is not None:
            refill = (t - self._last_refill) * self.rate_per_s
            self._tokens = min(float(self.capacity), self._tokens + refill)
        self._last_refill = t

        if self._tokens + _EPSILON >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter allowing ``limit`` requests per ``window_s``.

    Windows are aligned to multiples of ``window_s`` on the timestamp axis.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = _positive_int("limit", limit)
        self.window_s = _positive_finite("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0
        self._clock = _MonotonicClock()

    def request(self, timestamp: float) -> Decision:
        t = self._clock.advance(timestamp)
        index = math.floor(t / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous, self._current = 0, 0
        elif index == self._window_index + 1:
            self._previous, self._current = self._current, 0
        self._window_index = index

        elapsed = t - index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            remaining = max(0.0, self.limit - self._estimate(elapsed))
            return Decision(t, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(t, False, self._retry_after(elapsed), remaining)

    def _estimate(self, elapsed: float) -> float:
        weight = (self.window_s - elapsed) / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float) -> float:
        # Headroom the decaying previous-window share must shrink to.
        headroom = self.limit - 1 - self._current
        if headroom >= 0 and self._previous > 0:
            allowed_at = self.window_s * (1 - headroom / self._previous)
            return max(0.0, allowed_at - elapsed)
        # The current window alone is full: wait for it to become the
        # previous window and decay until one more request fits.
        decay = self.window_s * (1 - (self.limit - 1) / self._current)
        return (self.window_s - elapsed) + max(0.0, decay)


def simulate(limiter: Limiter, trace: Iterable[float]) -> SimulationResult:
    """Replay request ``trace`` timestamps through ``limiter``.

    The whole trace is validated first, so a non-monotonic or non-finite
    timestamp raises ``ValueError`` without touching the limiter's state.
    """
    timestamps = [_timestamp(value) for value in trace]
    if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.request(t) for t in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total_requests=total,
        allowed_count=allowed,
        rejected_count=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
