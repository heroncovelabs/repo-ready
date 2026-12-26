"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller; no wall-clock is ever read:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate_per_s``. Each request costs one token; bursts up to ``capacity``
  are absorbed immediately.
- :class:`SlidingWindowCounter`: allows ``limit`` requests per ``window_s``
  using the sliding-window-counter approximation, where the previous fixed
  window's count is weighted by how much of it still overlaps the sliding
  window.

Each call to ``allow(timestamp)`` returns a :class:`Decision` with the
allow/deny outcome, ``retry_after_s`` (how long until the same request would
be allowed, ``0.0`` when allowed) and the remaining quota. :func:`simulate`
runs a whole trace of timestamps through a limiter and aggregates rejection
statistics.

Invalid parameters and non-finite or decreasing timestamps raise
:class:`ValueError` before any limiter state is changed. Only the Python
standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance absorbing float rounding, e.g. 0.3 - 0.2 refilling 0.9999999999999998 tokens.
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
    """Per-request decisions plus aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def allow(self, timestamp: float) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


def _check_monotonic(previous: float | None, timestamp: float) -> None:
    if previous is not None and timestamp < previous:
        raise ValueError(f"timestamp {timestamp!r} is earlier than previous timestamp {previous!r}")


class TokenBucket:
    """Token bucket starting full, refilled at ``rate_per_s`` up to ``capacity``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        self._tokens = self.capacity
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp)
        _check_monotonic(self._last, now)
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s`` from timestamp 0.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def _advance(self, now: float) -> int:
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0
            self._current = 0
        self._window_index = index
        return index

    def allow(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp)
        _check_monotonic(self._last, now)
        self._last = now
        index = self._advance(now)

        fraction = now / self.window_s - index
        weighted = self._previous * (1 - fraction) + self._current
        if weighted + 1 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - weighted - 1))
        retry_after = self._retry_after(now, index)
        return Decision(now, False, retry_after, max(0.0, self.limit - weighted))

    def _retry_after(self, now: float, index: int) -> float:
        """Seconds until ``previous * (1 - fraction) + current + 1 <= limit`` holds."""
        if self._current + 1 <= self.limit:
            # Still possible in this window once the previous window's weight decays.
            fraction = 1 - (self.limit - self._current - 1) / self._previous
            allowed_at = (index + fraction) * self.window_s
        else:
            # The current count alone is full; it becomes the decaying previous window.
            fraction = 1 - (self.limit - 1) / self._current
            allowed_at = (index + 1 + fraction) * self.window_s
        return max(0.0, allowed_at - now)


def simulate(limiter: Limiter, trace: Sequence[float]) -> SimulationResult:
    """Run every timestamp in ``trace`` through ``limiter`` and aggregate the outcomes.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter unchanged.
    """
    previous: float | None = None
    for value in trace:
        timestamp = _require_timestamp(value)
        _check_monotonic(previous, timestamp)
        previous = timestamp

    decisions = tuple(limiter.allow(timestamp) for timestamp in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
