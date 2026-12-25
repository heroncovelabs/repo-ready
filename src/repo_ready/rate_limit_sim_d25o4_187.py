"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven exclusively by explicit float timestamps supplied by
the caller; nothing here reads a clock, sleeps, or touches the network. This
makes API-quota behaviour reproducible for bursty request traces: the same
trace always yields the same allow/deny decisions and ``retry_after_s`` hints.

Invalid configuration and non-monotonic or non-finite timestamps fail closed
with ``ValueError`` before any limiter state is mutated.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance absorbing float drift so that e.g. ten refills of 0.1 token count
# as one full token, and retrying exactly at ``retry_after_s`` succeeds.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request against a limiter."""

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
    denied: int
    rejection_rate: float
    max_retry_after_s: float


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


class _Limiter:
    """Shared timestamp bookkeeping for both limiters."""

    def __init__(self) -> None:
        self._last_t: float | None = None

    def _advance(self, t: float) -> float:
        t = _timestamp(t)
        if self._last_t is not None and t < self._last_t:
            raise ValueError(f"timestamp {t} precedes previous timestamp {self._last_t}")
        self._last_t = t
        return t

    def _check_cost(self, cost: float, ceiling: float) -> float:
        cost = _positive("cost", cost)
        if cost > ceiling:
            raise ValueError(f"cost {cost} can never be satisfied (maximum {ceiling})")
        return cost

    def request(self, t: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Bucket of ``capacity`` tokens refilled continuously at ``rate`` tokens/s.

    The bucket starts full, so a burst of up to ``capacity`` requests is
    absorbed immediately; sustained throughput is bounded by ``rate``.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        super().__init__()
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity

    def request(self, t: float, cost: float = 1.0) -> Decision:
        cost = self._check_cost(cost, self.capacity)
        previous = self._last_t
        t = self._advance(t)
        if previous is not None:
            self._tokens = min(self.capacity, self._tokens + (t - previous) * self.rate)
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Approximate sliding window of ``limit`` units per ``window_s`` seconds.

    Counts are kept for fixed windows aligned to multiples of ``window_s``;
    the previous window's count is weighted by how much of it still overlaps
    the sliding window ending at the request timestamp.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, t: float) -> float:
        """Shift fixed windows up to ``t``; return seconds elapsed in the current one."""
        index = math.floor(t / self.window_s)
        if self._window_index is not None and index != self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0.0
            self._current = 0.0
        self._window_index = index
        return t - index * self.window_s

    def _estimate(self, elapsed: float) -> float:
        return self._previous * (1.0 - elapsed / self.window_s) + self._current

    def request(self, t: float, cost: float = 1.0) -> Decision:
        cost = self._check_cost(cost, self.limit)
        t = self._advance(t)
        elapsed = self._roll(t)
        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(t, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(t, False, self._retry_after(elapsed, cost), remaining)

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Seconds until ``cost`` units fit, assuming no further admitted requests."""
        headroom = self.limit - cost
        if self._current <= headroom:
            # Fits within this window once the previous window's weight decays.
            fits_at = self.window_s * (1.0 - (headroom - self._current) / self._previous)
            return max(0.0, fits_at - elapsed)
        # Wait for the next window, where the current count becomes the
        # decaying previous count.
        fits_at = self.window_s * (1.0 - headroom / self._current)
        return (self.window_s - elapsed) + max(0.0, fits_at)


def simulate(limiter: _Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``trace`` timestamps through ``limiter``.

    The whole trace is validated as finite and non-decreasing before any
    request is applied, so an invalid trace leaves the limiter untouched.
    """
    timestamps = [_timestamp(t) for t in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")
    decisions = tuple(limiter.request(t, cost) for t in timestamps)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
