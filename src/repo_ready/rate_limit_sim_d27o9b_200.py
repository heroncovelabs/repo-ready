"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and lets bursts of up to ``capacity`` requests through at once.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, then adding the current window's count.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

All parameters fail closed: non-positive or non-finite rates, capacities,
limits, windows and costs, as well as timestamps that go backwards, raise
``ValueError`` before any state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding in refill/weighting arithmetic, so e.g.
# ten refills of 0.1 tokens reliably add up to one whole token.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the minimum wait after which the same request would be allowed if no
    other requests arrive.  ``remaining`` is the capacity left after the
    decision (tokens for a bucket, request slots for a window counter).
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


class RateLimiter(Protocol):
    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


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
    """Token bucket holding at most ``capacity`` tokens, refilled continuously.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self.tokens = tokens
        self._last: float | None = None

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and could never be allowed")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")

        if self._last is not None:
            self.tokens = min(self.capacity, self.tokens + (now - self._last) * self.rate_per_s)
        self._last = now

        if self.tokens + _EPSILON >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(now, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` request units per ``window_s``.

    Fixed windows are aligned at multiples of ``window_s``.  The estimated
    usage at time ``t`` is ``previous * (1 - elapsed / window_s) + current``
    where ``elapsed`` is the time since the current window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_start: float | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and could never be allowed")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now

        self._advance(now)
        elapsed = now - self._window_start
        estimate = self._estimate(elapsed)

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _advance(self, now: float) -> None:
        window_start = math.floor(now / self.window_s) * self.window_s
        if self._window_start is None:
            self._window_start = window_start
            return
        windows_passed = round((window_start - self._window_start) / self.window_s)
        if windows_passed == 1:
            self._previous = self._current
            self._current = 0.0
        elif windows_passed > 1:
            self._previous = 0.0
            self._current = 0.0
        self._window_start = window_start

    def _estimate(self, elapsed: float) -> float:
        return self._previous * (1.0 - elapsed / self.window_s) + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Earliest wait until ``cost`` fits, assuming no further requests."""
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            # Still inside the current window once enough of the previous
            # window's weight has decayed.
            target = self.window_s * (1.0 - headroom / self._previous)
            if target < self.window_s:
                return max(0.0, target - elapsed)
        # Otherwise wait for the next window, where the current count decays.
        until_next = self.window_s - elapsed
        if self._current <= self.limit - cost:
            return until_next
        return until_next + self.window_s * (1.0 - (self.limit - cost) / self._current)


def simulate(limiter: RateLimiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` timestamps through ``limiter``, one request each.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = [_timestamp(value) for value in trace]
    _positive("cost", cost)
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.try_acquire(now, cost) for now in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total_requests=len(decisions),
        allowed_count=allowed,
        rejected_count=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
