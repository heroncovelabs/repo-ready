"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller, so simulations never consult a wall clock
and are fully reproducible:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``refill_rate_per_s``.  Bursts up to ``capacity`` are
  absorbed instantly.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window ending at ``now``.  Fixed windows are aligned to multiples
  of ``window_s`` starting at timestamp ``0``.

:func:`simulate` replays a request trace against a limiter and returns
per-request decisions plus aggregate rejection statistics.  Invalid
parameters and non-monotonic timestamps fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float comparisons so a request retried exactly at
# ``now + retry_after_s`` is allowed despite rounding error.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate statistics over a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


class Limiter(Protocol):
    def request(self, now: float, cost: float = 1.0) -> Decision: ...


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
    """Tracks the last timestamp seen and rejects any that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, now: object) -> float:
        timestamp = _timestamp(now)
        if self._last is not None and timestamp < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = timestamp
        return timestamp


class TokenBucket:
    """Token bucket holding ``capacity`` tokens refilled at a constant rate.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self,
        capacity: float,
        refill_rate_per_s: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(
                initial_tokens, (int, float)
            ):
                raise ValueError("initial_tokens must be a number")
            tokens = float(initial_tokens)
            if not math.isfinite(tokens) or not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def request(self, now: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens at time ``now``."""
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        timestamp = self._clock.advance(now)
        if self._last_refill is not None:
            elapsed = timestamp - self._last_refill
            self._tokens = min(
                self.capacity, self._tokens + elapsed * self.refill_rate_per_s
            )
        self._last_refill = timestamp

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.refill_rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s``.

    The estimated usage at ``now`` is the current fixed window's count plus
    the previous window's count weighted by its remaining overlap with the
    sliding window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._current + self._previous * weight

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Within the current window the estimate decays linearly as the
        # previous window slides out; solve for the elapsed time at which
        # the request first fits.
        headroom = self.limit - self._current - cost
        if headroom + _EPS >= 0:
            needed = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, needed - elapsed)
        # Otherwise wait for the next window, where the current count
        # becomes the decaying previous count.
        until_next = self.window_s - elapsed
        needed = 0.0
        if self._current > self.limit - cost:
            needed = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return until_next + needed

    def request(self, now: float, cost: float = 1.0) -> Decision:
        """Try to record ``cost`` units of usage at time ``now``."""
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        timestamp = self._clock.advance(now)
        self._roll(timestamp)
        elapsed = timestamp - self._window_index * self.window_s

        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - self._estimate(elapsed))
            return Decision(timestamp, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(timestamp, False, self._retry_after(elapsed, cost), remaining)


def simulate(
    limiter: Limiter,
    timestamps: Sequence[float],
    costs: Sequence[float] | None = None,
) -> SimulationResult:
    """Replay a request trace against ``limiter``.

    ``timestamps`` must be non-decreasing; equal timestamps model a burst.
    ``costs`` optionally gives a per-request cost (default ``1.0`` each).
    The whole trace is validated before any request is applied.
    """
    times = [_timestamp(value) for value in timestamps]
    if any(later < earlier for earlier, later in zip(times, times[1:])):
        raise ValueError("trace timestamps must be non-decreasing")
    if costs is None:
        weights = [1.0] * len(times)
    else:
        if len(costs) != len(times):
            raise ValueError("costs must match timestamps in length")
        weights = [_positive("cost", value) for value in costs]

    decisions = tuple(
        limiter.request(now, cost) for now, cost in zip(times, weights)
    )
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = len(decisions) - allowed
    stats = SimulationStats(
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max(
            (decision.retry_after_s for decision in decisions), default=0.0
        ),
    )
    return SimulationResult(decisions, stats)
