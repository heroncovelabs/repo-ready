"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so results are reproducible and never depend on the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per allowed request, absorbing
  bursts up to ``capacity``.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window, plus the current fixed window's count.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request decisions plus aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps raise ``ValueError`` before
any state is changed, so a bad input never yields an "allowed" decision.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding (e.g. 0.3 - 0.2 elapsed at 10 tokens/s
# yielding 0.9999999999999998 tokens) so exact refills are not denied.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` when allowed, otherwise the minimum wait
    after ``timestamp`` until the same request would be allowed (assuming no
    other requests).  ``remaining`` is the quota left after this request.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total_requests: int
    allowed_count: int
    rejected_count: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def check(self, timestamp: float, cost: float = 1.0) -> Decision: ...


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
        now = _timestamp(value)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens refilled at ``rate_per_s``.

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
            tokens = float(initial_tokens)
            if not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def check(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        now = self._clock.advance(timestamp)
        if self._last_refill is not None:
            refilled = self._tokens + (now - self._last_refill) * self.rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last_refill = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Fixed windows are aligned to multiples of ``window_s``.  The estimated
    usage at time ``t`` is ``previous * (1 - elapsed / window_s) + current``
    where ``elapsed`` is the time since the current fixed window began.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        return self._previous * (1 - elapsed / self.window_s) + self._current

    def check(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        now = self._clock.advance(timestamp)
        self._roll(now)
        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        elapsed = now - window_start
        usage = self._estimate(elapsed)

        if usage + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - usage - cost)
            return Decision(now, True, 0.0, remaining)
        retry_after = self._retry_at(window_start, cost) - now
        return Decision(now, False, max(0.0, retry_after), max(0.0, self.limit - usage))

    def _retry_at(self, window_start: float, cost: float) -> float:
        """Earliest time the request fits, assuming no further accepted usage."""
        room = self.limit - cost - self._current
        if room >= 0 and self._previous > 0:
            needed = self.window_s * (1 - room / self._previous)
            if needed < self.window_s:
                return window_start + needed
        # The current window cannot fit it; in the next window the current
        # count becomes the decaying previous count.
        next_start = window_start + self.window_s
        room = self.limit - cost
        if self._current <= room:
            return next_start
        return next_start + self.window_s * (1 - room / self._current)


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``trace`` timestamps through ``limiter``.

    The whole trace is validated (finite, non-decreasing) before any request
    is applied, so an invalid trace leaves the limiter untouched.
    """
    timestamps = [_timestamp(value) for value in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    decisions = tuple(limiter.check(ts, cost) for ts in timestamps)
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
