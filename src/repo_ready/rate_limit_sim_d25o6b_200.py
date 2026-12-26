"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) supplied
by the caller; no wall-clock is ever read, so a given trace always yields the
same decisions.

- :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate_per_s``.  A request is allowed when ``cost`` tokens are available.
- :class:`SlidingWindowCounter` keeps per-window counts aligned to multiples of
  ``window_s`` and estimates the rolling count as
  ``previous * (1 - elapsed / window_s) + current``.  A request is allowed when
  the estimate plus ``cost`` stays within ``limit``.

Every decision reports ``retry_after_s``: ``0.0`` when allowed, otherwise the
shortest wait after which the same request would be allowed (assuming no other
traffic).  :func:`simulate` replays a trace and aggregates rejection stats.

Invalid input fails closed: non-positive or non-finite rates, capacities,
limits, windows or costs, costs that could never be satisfied, and timestamps
that are non-finite or move backwards all raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Iterable
from typing import Protocol, Union

# Absorbs float rounding so that waiting exactly ``retry_after_s`` succeeds.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request at ``timestamp``.

    ``remaining`` is the capacity left after the decision: whole-or-fractional
    tokens for :class:`TokenBucket`, or ``limit`` minus the estimated rolling
    count for :class:`SlidingWindowCounter`.
    """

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
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def _require_timestamp(value: float, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    if last is not None and value < last:
        raise ValueError(f"timestamps must be non-decreasing: {value!r} < {last!r}")
    return float(value)


def _require_cost(cost: float, maximum: float) -> float:
    cost = _require_positive("cost", cost)
    if cost > maximum:
        raise ValueError(f"cost {cost!r} exceeds maximum {maximum!r} and can never be allowed")
    return cost


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s`` up to ``capacity``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp, self._last)
        cost = _require_cost(cost, self.capacity)
        if self._last is not None:
            elapsed = timestamp - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = timestamp

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per rolling ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is not None and index != self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0.0
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Shortest wait until ``cost`` fits, assuming no further traffic."""
        headroom = self.limit - cost - self._current
        if headroom >= 0:
            # Wait inside this window for the previous window's weight to decay.
            needed = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes "previous".
        until_next = self.window_s - elapsed
        next_headroom = self.limit - cost
        needed = self.window_s * (1.0 - next_headroom / self._current)
        return until_next + max(0.0, needed)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp, self._last)
        cost = _require_cost(cost, self.limit)
        self._last = timestamp
        self._advance(timestamp)
        elapsed = timestamp - self._window_index * self.window_s

        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - self._estimate(elapsed))
            return Decision(timestamp, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(timestamp, False, self._retry_after(elapsed, cost), remaining)


TraceEntry = Union[float, tuple[float, float]]


def simulate(limiter: Limiter, trace: Iterable[TraceEntry]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and aggregate the decisions.

    Each entry is either a timestamp (cost ``1``) or a ``(timestamp, cost)``
    pair.  Timestamps must be finite and non-decreasing.
    """
    decisions: list[Decision] = []
    for entry in trace:
        if isinstance(entry, tuple):
            if len(entry) != 2:
                raise ValueError(f"trace entry must be (timestamp, cost), got {entry!r}")
            timestamp, cost = entry
        else:
            timestamp, cost = entry, 1.0
        decisions.append(limiter.request(timestamp, cost))

    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
