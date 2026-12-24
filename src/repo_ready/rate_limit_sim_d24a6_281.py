"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so results are reproducible and never depend on the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per allowed request, so bursts up to
  ``capacity`` are absorbed immediately.
* :class:`SlidingWindowCounter` approximates a sliding window of
  ``window_s`` seconds by weighting the previous fixed window's count by the
  fraction of it still inside the sliding window.

:func:`simulate` replays a request trace against a limiter and returns the
per-request :class:`Decision` list plus aggregate rejection statistics.
Invalid parameters and non-monotonic timestamps raise :class:`ValueError`
before any limiter state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding when comparing token/request counts.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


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


def _check_monotonic(last: float | None, timestamp: float) -> None:
    if last is not None and timestamp < last:
        raise ValueError(f"timestamp {timestamp!r} precedes previous timestamp {last!r}")


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        _check_monotonic(self._last, timestamp)

        if self._last is not None:
            refill = (timestamp - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = timestamp

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned to multiples of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _roll(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        _check_monotonic(self._last, timestamp)

        self._roll(timestamp)
        self._last = timestamp
        start = self._window_index * self.window_s
        elapsed_fraction = (timestamp - start) / self.window_s
        estimate = self._previous * (1.0 - elapsed_fraction) + self._current

        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(timestamp, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_at(start, cost) - timestamp
        return Decision(timestamp, False, max(0.0, retry_after), max(0.0, self.limit - estimate))

    def _retry_at(self, start: float, cost: float) -> float:
        """Earliest time at which a request of ``cost`` would be allowed."""
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            # The previous window's weight decays enough within this window.
            return start + (1.0 - headroom / self._previous) * self.window_s
        # Wait for the next window, where the current count becomes the decaying one.
        next_start = start + self.window_s
        if self._current <= 0:
            return next_start
        fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return next_start + fraction * self.window_s


def simulate(
    limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0
) -> SimulationResult:
    """Replay ``timestamps`` (non-decreasing) against ``limiter``.

    The whole trace is validated before the first request is applied, so an
    invalid trace raises :class:`ValueError` without mutating the limiter.
    """
    _require_positive("cost", cost)
    trace = [_require_timestamp(ts) for ts in timestamps]
    for previous, current in zip(trace, trace[1:]):
        _check_monotonic(previous, current)

    decisions = tuple(limiter.acquire(ts, cost) for ts in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    denied = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
