"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
nothing here reads the wall clock, so a given trace always yields the same
decisions. Every request costs one unit of quota.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

# Tolerance for float comparisons so that retrying exactly at ``retry_after_s``
# is admitted despite rounding in the refill arithmetic.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: SimulationStats


class Limiter(Protocol):
    def acquire(self, timestamp: float) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _require_capacity(name: str, value: float) -> float:
    capacity = _require_positive(name, value)
    if capacity < 1:
        raise ValueError(f"{name} must be at least 1 to admit any request, got {value!r}")
    return capacity


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


def _require_monotonic(previous: float | None, timestamp: float) -> None:
    if previous is not None and timestamp < previous:
        raise ValueError(f"timestamp {timestamp!r} precedes previous timestamp {previous!r}")


class TokenBucket:
    """Bucket of ``capacity`` tokens refilled continuously at ``rate_per_s``.

    The bucket starts full, so bursts up to ``capacity`` are absorbed at once.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_capacity("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def acquire(self, timestamp: float) -> Decision:
        t = _require_timestamp(timestamp)
        _require_monotonic(self._last, t)
        if self._last is not None:
            self._tokens = min(self.capacity, self._tokens + (t - self._last) * self.rate_per_s)
        self._last = t

        if self._tokens + _EPS >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Approximate sliding window of ``window_s`` seconds admitting ``limit`` requests.

    Counts are kept for the current and previous fixed windows; the previous
    count is weighted by how much of it still overlaps the sliding window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_capacity("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def _roll(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _weighted(self, t: float) -> float:
        assert self._window_index is not None
        elapsed = t - self._window_index * self.window_s
        overlap = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * overlap + self._current

    def _retry_after(self, t: float) -> float:
        assert self._window_index is not None
        window_end = (self._window_index + 1) * self.window_s
        if self._current + 1 <= self.limit:
            # The previous window's weight decays enough within this window.
            fraction = 1.0 - (self.limit - self._current - 1) / self._previous
            return max(0.0, self._window_index * self.window_s + fraction * self.window_s - t)
        # The current window alone is full; wait for it to decay in the next one.
        fraction = 1.0 - (self.limit - 1) / self._current
        return (window_end - t) + fraction * self.window_s

    def acquire(self, timestamp: float) -> Decision:
        t = _require_timestamp(timestamp)
        _require_monotonic(self._last, t)
        self._last = t
        self._roll(t)

        weighted = self._weighted(t)
        if weighted + 1.0 <= self.limit + _EPS:
            self._current += 1
            return Decision(t, True, 0.0, max(0.0, self.limit - weighted - 1.0))
        return Decision(t, False, self._retry_after(t), max(0.0, self.limit - weighted))


def _validate_trace(timestamps: Iterable[float]) -> list[float]:
    trace: list[float] = []
    for value in timestamps:
        t = _require_timestamp(value)
        _require_monotonic(trace[-1] if trace else None, t)
        trace.append(t)
    return trace


def simulate(limiter: Limiter, timestamps: Sequence[float]) -> SimulationResult:
    """Feed a request trace through ``limiter`` and collect decisions and stats.

    The whole trace is validated before the limiter is touched, so an invalid
    trace raises ``ValueError`` without consuming any quota.
    """
    trace = _validate_trace(timestamps)
    decisions = tuple(limiter.acquire(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
    )
    return SimulationResult(decisions, stats)
