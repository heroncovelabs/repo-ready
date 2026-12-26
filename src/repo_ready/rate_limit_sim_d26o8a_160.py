"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller, so results never depend on the wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate_per_s``.  It starts full, so bursts up to ``capacity`` are absorbed.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  using the classic two-window approximation: the previous fixed window's
  count is weighted by how much of it still overlaps the sliding window.

Every request costs one unit.  ``simulate`` replays a trace of timestamps
through a limiter and returns per-request decisions plus aggregate rejection
statistics.  Invalid parameters and non-monotonic timestamps raise
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float rounding so that retrying exactly at ``retry_after_s``
# is admitted.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is 0.0 for allowed requests; for denied requests it is the
    minimum wait before the same request would be allowed, assuming no other
    traffic.  ``remaining`` is the request capacity left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics of a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float) -> Decision: ...


def _require_positive_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


def _validate_trace(trace: Sequence[float]) -> list[float]:
    timestamps = [_require_timestamp(t) for t in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    return timestamps


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: int) -> None:
        self.rate_per_s = _require_positive_number(rate_per_s, "rate_per_s")
        self.capacity = _require_positive_int(capacity, "capacity")
        self._tokens = float(self.capacity)
        self._last: float | None = None

    def acquire(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp)
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(float(self.capacity), self._tokens + refill)
        self._last = now

        if self._tokens + _EPSILON >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s`` from timestamp 0.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = _require_positive_int(limit, "limit")
        self.window_s = _require_positive_number(window_s, "window_s")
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

    def acquire(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        assert self._window_index is not None
        elapsed = now - self._window_index * self.window_s
        weight = 1.0 - elapsed / self.window_s
        estimate = self._previous * weight + self._current

        if estimate + 1.0 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1.0))
        return Decision(
            now,
            False,
            self._retry_after(elapsed),
            max(0.0, self.limit - estimate),
        )

    def _retry_after(self, elapsed: float) -> float:
        """Wait until the weighted estimate leaves room for one request."""
        headroom = self.limit - 1 - self._current
        if headroom >= 0:
            # Room appears within the current window as the previous one decays.
            target_weight = headroom / self._previous
            return self.window_s * (1.0 - target_weight) - elapsed
        # The current window is full: wait for it to become the previous one
        # and decay enough (``_current`` > ``limit - 1`` here, so it is > 0).
        target_weight = (self.limit - 1) / self._current
        return (self.window_s - elapsed) + self.window_s * (1.0 - target_weight)


def simulate(limiter: Limiter, trace: Sequence[float]) -> SimulationResult:
    """Replay ``trace`` timestamps through ``limiter`` and summarise the result.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = _validate_trace(trace)
    decisions = tuple(limiter.acquire(t) for t in timestamps)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
