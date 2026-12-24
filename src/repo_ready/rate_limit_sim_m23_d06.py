"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so that simulations are reproducible:

* :class:`TokenBucket` -- a bucket of ``capacity`` tokens refilled continuously
  at ``rate_per_s``; each request consumes one token.
* :class:`SlidingWindowCounter` -- the classic two-bucket approximation of a
  sliding window: the previous fixed window's count is weighted by how much of
  it still overlaps the sliding window, plus the current window's count.

Each request yields a :class:`Decision`; :func:`simulate` runs a whole trace
and aggregates rejection statistics. Invalid parameters and non-monotonic
timestamps raise ``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Union

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance absorbing float rounding so that retrying exactly after
# ``retry_after_s`` succeeds (e.g. ten 0.1s refills summing to 0.9999999).
_EPS = 1e-9

Limiter = Union["TokenBucket", "SlidingWindowCounter"]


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

    decisions: Tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


def _positive_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return number


def _check_monotonic(last: Optional[float], timestamp: float) -> None:
    if last is not None and timestamp < last:
        raise ValueError(
            f"timestamps must be non-decreasing: {timestamp!r} < {last!r}"
        )


class TokenBucket:
    """Token bucket starting full, refilled at ``rate_per_s`` up to ``capacity``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive_number("rate_per_s", rate_per_s)
        self.capacity = _positive_number("capacity", capacity)
        if self.capacity < 1:
            raise ValueError(
                f"capacity must be at least 1 token per request, got {capacity!r}"
            )
        self._tokens = self.capacity
        self._last: Optional[float] = None

    @property
    def last_timestamp(self) -> Optional[float]:
        return self._last

    def request(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        _check_monotonic(self._last, now)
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
    """Sliding-window-counter limiter allowing ``limit`` requests per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s``. The estimated count
    at time ``t`` is ``prev * (1 - elapsed / window_s) + curr`` where
    ``elapsed`` is the time since the current fixed window started.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive_number("window_s", window_s)
        self._window_index: Optional[int] = None
        self._prev = 0
        self._curr = 0
        self._last: Optional[float] = None

    @property
    def last_timestamp(self) -> Optional[float]:
        return self._last

    def _roll(self, now: float) -> float:
        """Advance to the fixed window containing ``now``; return its start."""
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._prev, self._curr = 0, 0
        elif index == self._window_index + 1:
            self._prev, self._curr = self._curr, 0
        self._window_index = index
        return index * self.window_s

    def _estimate(self, elapsed: float) -> float:
        weight = 1 - elapsed / self.window_s
        return self._prev * weight + self._curr

    def _retry_after(self, elapsed: float) -> float:
        # Earliest delay after which the estimate drops to ``limit - 1``.
        target = self.limit - 1
        if self._curr > target:
            # Only the next window's decaying weight on ``curr`` can help.
            offset = self.window_s * (1 - target / self._curr)
            return (self.window_s - elapsed) + offset
        offset = self.window_s * (1 - (target - self._curr) / self._prev)
        return max(0.0, offset - elapsed)

    def request(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        _check_monotonic(self._last, now)
        elapsed = now - self._roll(now)
        self._last = now

        estimate = self._estimate(elapsed)
        if estimate + 1 <= self.limit + _EPS:
            self._curr += 1
            remaining = max(0.0, self.limit - (estimate + 1))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(elapsed), remaining)


def _validate_trace(limiter: Limiter, trace: Iterable[float]) -> List[float]:
    timestamps = [_timestamp(value) for value in trace]
    last = limiter.last_timestamp
    for now in timestamps:
        _check_monotonic(last, now)
        last = now
    return timestamps


def simulate(limiter: Limiter, trace: Sequence[float]) -> SimulationResult:
    """Run every timestamp in ``trace`` through ``limiter``.

    The whole trace is validated first, so an invalid trace raises
    ``ValueError`` without consuming any quota.
    """
    timestamps = _validate_trace(limiter, trace)
    decisions = tuple(limiter.request(now) for now in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    return SimulationResult(decisions, total, allowed, rejected, rate)
