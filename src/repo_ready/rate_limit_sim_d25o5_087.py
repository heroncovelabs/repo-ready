"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller; no wall clock is ever consulted:

- :class:`TokenBucket`: a bucket of ``capacity`` tokens refilled continuously
  at ``rate_per_s``. Bursts up to ``capacity`` are absorbed immediately.
- :class:`SlidingWindowCounter`: fixed windows of ``window_s`` seconds aligned
  to ``t = 0``; the request count is estimated as the current window's count
  plus the previous window's count weighted by how much of it still overlaps
  the sliding window.

Each :meth:`request` returns a :class:`Decision` with the allow/deny verdict,
``retry_after_s`` (how long a denied request must wait before the same cost
would be admitted) and the remaining quota. :func:`simulate` replays a whole
trace and aggregates rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
:class:`ValueError`. Only the Python standard library is used.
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

# Absorbs float rounding so a request retried exactly at ``retry_after_s``
# is admitted.
_EPS = 1e-9


def _check_positive(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a finite positive number")
    return float(value)


def _check_timestamp(t: object, last: float | None) -> float:
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(t):
        raise ValueError("timestamp must be finite")
    if last is not None and t < last:
        raise ValueError(f"timestamps must be non-decreasing: {t} < {last}")
    return float(t)


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    t: float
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
    def request(self, t: float, cost: float = 1.0) -> Decision: ...


class TokenBucket:
    """Token bucket holding at most ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        self.rate_per_s = _check_positive(rate_per_s, "rate_per_s")
        self.capacity = _check_positive(capacity, "capacity")
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(
                initial_tokens, (int, float)
            ):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
            tokens = float(initial_tokens)
        self.tokens = tokens
        self._last_t: float | None = None

    def request(self, t: float, cost: float = 1.0) -> Decision:
        cost = _check_positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        t = _check_timestamp(t, self._last_t)
        if self._last_t is not None:
            elapsed = t - self._last_t
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self._last_t = t

        if self.tokens + _EPS >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(t, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting at most ``limit`` cost per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _check_positive(limit, "limit")
        self.window_s = _check_positive(window_s, "window_s")
        self._window_index = 0
        self._prev_count = 0.0
        self._curr_count = 0.0
        self._last_t: float | None = None

    def _advance(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if index == self._window_index + 1:
            self._prev_count = self._curr_count
            self._curr_count = 0.0
        elif index > self._window_index + 1:
            self._prev_count = 0.0
            self._curr_count = 0.0
        self._window_index = index

    def _retry_at(self, cost: float) -> float:
        """Earliest timestamp at which ``cost`` would be admitted."""
        window_start = self._window_index * self.window_s
        if self._curr_count + cost <= self.limit:
            # Blocked only by the previous window's decaying weight.
            fraction = 1 - (self.limit - self._curr_count - cost) / self._prev_count
            return window_start + fraction * self.window_s
        # Blocked by the current window: wait until its weight decays enough
        # in the next window.
        fraction = 1 - (self.limit - cost) / self._curr_count
        return window_start + self.window_s + fraction * self.window_s

    def request(self, t: float, cost: float = 1.0) -> Decision:
        cost = _check_positive(cost, "cost")
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        t = _check_timestamp(t, self._last_t)
        self._last_t = t
        self._advance(t)

        elapsed_fraction = (t - self._window_index * self.window_s) / self.window_s
        estimate = self._prev_count * (1 - elapsed_fraction) + self._curr_count
        if estimate + cost <= self.limit + _EPS:
            self._curr_count += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(t, True, 0.0, remaining)
        retry_after = max(0.0, self._retry_at(cost) - t)
        return Decision(t, False, retry_after, max(0.0, self.limit - estimate))


def simulate(
    limiter: Limiter, trace: Iterable[float], cost: float = 1.0
) -> SimulationResult:
    """Replay request timestamps ``trace`` through ``limiter``.

    Raises :class:`ValueError` if the trace is not non-decreasing.
    """
    decisions = tuple(limiter.request(t, cost) for t in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
