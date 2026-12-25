"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller, so identical traces always yield identical
decisions:

- :class:`TokenBucket`: holds up to ``capacity`` tokens and refills at
  ``rate_per_s``; a request is allowed when enough tokens are available.
- :class:`SlidingWindowCounter`: approximates a sliding window of
  ``window_s`` seconds by weighting the previous fixed window's count by the
  fraction of it still overlapping the sliding window.

``simulate`` replays a trace of request timestamps against a limiter and
returns per-request decisions plus aggregate rejection stats. Invalid
parameters and non-monotonic timestamps raise :class:`ValueError` before any
limiter state changes. Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "Decision",
    "Limiter",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance absorbing float drift, e.g. ``3 * 0.1`` refilling to 0.3 tokens.
_EPSILON = 1e-9


def _check_positive(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a finite positive number")
    return float(value)


def _check_timestamp(value: object, field: str = "timestamp") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return float(value)


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: ``remaining`` is quota left after it."""

    timestamp_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


class Limiter(Protocol):
    def check_request(self, now: float, cost: float = 1.0) -> float: ...

    def request(self, now: float, cost: float = 1.0) -> Decision: ...


class _ClockedLimiter:
    """Shared request validation and monotonic-clock bookkeeping."""

    def __init__(self, start_s: float, max_cost: float) -> None:
        self._last_s = _check_timestamp(start_s, "start_s")
        self._max_cost = max_cost

    def check_request(self, now: float, cost: float = 1.0) -> float:
        """Return ``cost`` as a float, or raise ``ValueError`` without side effects."""
        if _check_timestamp(now) < self._last_s:
            raise ValueError(
                f"timestamp {now} precedes previous timestamp {self._last_s}"
            )
        cost = _check_positive(cost, "cost")
        if cost > self._max_cost:
            raise ValueError(f"cost {cost} can never fit within {self._max_cost}")
        return cost


class TokenBucket(_ClockedLimiter):
    """Token bucket starting full at ``start_s``."""

    def __init__(self, rate_per_s: float, capacity: float, start_s: float = 0.0) -> None:
        self.rate_per_s = _check_positive(rate_per_s, "rate_per_s")
        self.capacity = _check_positive(capacity, "capacity")
        super().__init__(start_s, self.capacity)
        self._tokens = self.capacity

    def _tokens_at(self, now: float) -> float:
        refilled = self._tokens + (now - self._last_s) * self.rate_per_s
        return min(self.capacity, refilled)

    def request(self, now: float, cost: float = 1.0) -> Decision:
        cost = self.check_request(now, cost)
        tokens = self._tokens_at(now)
        self._last_s = float(now)
        if tokens + _EPSILON >= cost:
            self._tokens = max(0.0, tokens - cost)
            return Decision(self._last_s, True, 0.0, self._tokens)
        self._tokens = tokens
        retry_after = (cost - tokens) / self.rate_per_s
        return Decision(self._last_s, False, retry_after, tokens)


class SlidingWindowCounter(_ClockedLimiter):
    """Sliding-window counter with fixed windows aligned to ``start_s``."""

    def __init__(self, limit: float, window_s: float, start_s: float = 0.0) -> None:
        self.limit = _check_positive(limit, "limit")
        self.window_s = _check_positive(window_s, "window_s")
        super().__init__(start_s, self.limit)
        self._start_s = self._last_s
        self._window_index = 0
        self._current = 0.0
        self._previous = 0.0

    def _advance(self, now: float) -> None:
        index = math.floor((now - self._start_s) / self.window_s)
        if index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
        elif index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
        self._window_index = index
        self._last_s = float(now)

    def _estimate(self, now: float) -> float:
        window_start = self._start_s + self._window_index * self.window_s
        overlap = 1.0 - (now - window_start) / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        """Seconds until ``cost`` fits, assuming no further requests."""
        window_start = self._start_s + self._window_index * self.window_s
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # Fits later in this window once the previous window decays enough.
            fraction = 1.0 - headroom / self._previous
            ready_at = window_start + fraction * self.window_s
        else:
            # Must wait for the current window to become the previous one.
            fraction = 1.0 - (self.limit - cost) / self._current
            ready_at = window_start + (1.0 + fraction) * self.window_s
        return max(0.0, ready_at - now)

    def request(self, now: float, cost: float = 1.0) -> Decision:
        cost = self.check_request(now, cost)
        self._advance(now)
        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(self._last_s, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(self._last_s, False, self._retry_after(now, cost), remaining)


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def simulate(
    limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0
) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter``; the whole trace is validated first."""
    trace = list(timestamps)
    previous = None
    for now in trace:
        limiter.check_request(now, cost)
        if previous is not None and now < previous:
            raise ValueError(f"trace is not monotonic: {now} after {previous}")
        previous = now
    decisions = tuple(limiter.request(now, cost) for now in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
