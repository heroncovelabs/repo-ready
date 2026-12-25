"""Deterministic rate-limit simulators for API quota planning.

Two classic limiters are modelled, both driven exclusively by explicit float
timestamps (seconds) so a simulation never consults the wall clock and always
replays identically:

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``refill_rate_per_s``.  Bursts up to ``capacity`` are
  absorbed immediately; sustained traffic is limited to the refill rate.
* :class:`SlidingWindowCounter` keeps request counts for fixed windows aligned
  to multiples of ``window_s`` and estimates the sliding-window usage as
  ``previous * (1 - elapsed / window_s) + current``.

:func:`simulate` replays a request trace through a limiter and returns the
per-request :class:`Decision` list together with aggregate rejection stats.
Invalid parameters and non-monotonic or non-finite timestamps fail closed
with ``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so e.g. ten 0.1-token refills grant a whole token.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: allowed or denied, and when to retry."""

    timestamp: float
    cost: float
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


class Limiter(Protocol):
    def check(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


def _require_cost(cost: float, ceiling: float, ceiling_name: str) -> float:
    cost = _require_positive("cost", cost)
    if cost > ceiling:
        raise ValueError(f"cost must not exceed {ceiling_name}")
    return cost


class TokenBucket:
    """Token-bucket limiter refilled continuously from explicit timestamps."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _require_positive("capacity", capacity)
        self.refill_rate_per_s = _require_positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity
        self._last: float | None = None

    def check(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Refill up to ``timestamp`` and try to spend ``cost`` tokens."""
        timestamp = _require_timestamp(timestamp)
        cost = _require_cost(cost, self.capacity, "capacity")
        if self._last is not None:
            if timestamp < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = timestamp - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate_per_s)
        self._last = timestamp

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.refill_rate_per_s
        return Decision(timestamp, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter over windows aligned to ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def check(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Roll windows forward to ``timestamp`` and try to admit ``cost``."""
        timestamp = _require_timestamp(timestamp)
        cost = _require_cost(cost, self.limit, "limit")
        if self._last is not None and timestamp < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = timestamp
        self._advance(math.floor(timestamp / self.window_s))

        window_start = self._window_index * self.window_s
        elapsed = timestamp - window_start
        weight = 1.0 - elapsed / self.window_s
        estimate = self._previous * weight + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(timestamp, cost, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        retry_after = self._retry_after(elapsed, cost)
        return Decision(timestamp, cost, False, retry_after, remaining)

    def _advance(self, index: int) -> None:
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Seconds until the decaying estimate leaves room for ``cost``."""
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # Admissible later in this window once the previous count decays.
            offset = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, offset - elapsed)
        # Must wait for the next window, where the current count decays.
        offset = self.window_s * max(0.0, 1.0 - (self.limit - cost) / self._current)
        return (self.window_s - elapsed) + offset


def simulate(limiter: Limiter, trace: Iterable[float | tuple[float, float]]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and aggregate the decisions.

    Each trace item is a timestamp (cost 1) or a ``(timestamp, cost)`` pair.
    The whole trace is validated for finite, non-decreasing timestamps and
    positive costs before the limiter is touched, so such an invalid trace
    leaves its state unchanged.  Costs above the limiter's capacity or limit
    are rejected by the limiter itself when that request is replayed.
    """
    requests: list[tuple[float, float]] = []
    previous: float | None = None
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("trace items must be timestamps or (timestamp, cost) pairs")
            timestamp, cost = _require_timestamp(item[0]), _require_positive("cost", item[1])
        else:
            timestamp, cost = _require_timestamp(item), 1.0
        if previous is not None and timestamp < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = timestamp
        requests.append((timestamp, cost))

    decisions = tuple(limiter.check(timestamp, cost) for timestamp, cost in requests)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        denied=total - allowed,
        rejection_rate=(total - allowed) / total if total else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
