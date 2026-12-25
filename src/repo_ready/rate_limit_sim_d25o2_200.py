"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never consult
the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and lets bursts drain the bucket.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the window
  ending at the request time.

Each request yields a :class:`Decision` with the allow/deny outcome, the
seconds to wait before an identical request could succeed (``retry_after_s``)
and the remaining quota.  :func:`simulate` replays a whole trace and adds
aggregate rejection statistics.  Invalid parameters and non-monotonic or
non-finite timestamps raise ``ValueError`` before any state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs floating-point drift so e.g. 10 s at 0.1 tokens/s refills a token.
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
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    return number


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, value: object) -> float:
        timestamp = _timestamp(value)
        if self._last is not None and timestamp < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = timestamp
        return timestamp


class TokenBucket:
    """Token bucket holding at most ``capacity`` tokens, refilled continuously."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            tokens = float(initial_tokens)
            if not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        now = self._clock.advance(timestamp)
        if self._last_refill is not None:
            refill = (now - self._last_refill) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_refill = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Windows are aligned to multiples of ``window_s``.  The estimated usage at
    time ``t`` is ``previous * (1 - elapsed / window_s) + current`` where
    ``elapsed`` is the time since the current window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        now = self._clock.advance(timestamp)
        elapsed = self._roll(now)
        estimate = self._previous * (1 - elapsed / self.window_s) + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _roll(self, now: float) -> float:
        """Move to the window containing ``now`` and return time elapsed in it."""
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            if index == self._window_index + 1:
                self._previous = self._current
            else:
                self._previous = 0.0
            self._current = 0.0
        self._window_index = index
        return now - index * self.window_s

    def _retry_after(self, elapsed: float, cost: float) -> float:
        if self._current + cost <= self.limit:
            # Decay of the previous window's weight alone frees enough quota.
            free = self.limit - self._current - cost
            needed = self.window_s * (1 - free / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes previous.
        to_next_window = self.window_s - elapsed
        needed = self.window_s * (1 - (self.limit - cost) / self._current)
        return to_next_window + max(0.0, needed)


def simulate(
    limiter: Limiter,
    timestamps: Iterable[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarize the outcome.

    The whole trace is validated (finite, non-decreasing) before the limiter
    sees any request, so an invalid trace leaves the limiter untouched.
    """
    trace = list(timestamps)
    clock = _MonotonicClock()
    for value in trace:
        clock.advance(value)
    _positive("cost", cost)

    decisions = tuple(limiter.acquire(value, cost) for value in trace)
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
