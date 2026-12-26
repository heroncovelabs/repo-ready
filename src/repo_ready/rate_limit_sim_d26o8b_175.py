"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller -- no wall-clock calls are ever made, so the
same trace always produces the same decisions:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate_per_s``. A request is allowed when enough tokens are available,
  which lets short bursts up to ``capacity`` through.
- :class:`SlidingWindowCounter`: allows ``limit`` requests per ``window_s``
  using the classic two-window approximation, where the previous fixed
  window's count is weighted by how much of it still overlaps the sliding
  window.

Every decision reports whether the request was allowed, how long to wait
before an identical request would be allowed (``retry_after_s``), and the
remaining quota. :func:`simulate` replays a whole trace and adds aggregate
rejection stats. Invalid parameters and non-monotonic timestamps fail closed
with :class:`ValueError`. Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Absolute tolerance for float comparisons, so that waiting exactly
# ``retry_after_s`` is enough despite rounding in the refill arithmetic.
_EPS = 1e-9


def _check_positive(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a finite positive number")
    return float(value)


def _check_timestamp(value: object, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    if last is not None and value < last:
        raise ValueError(f"timestamp {value} precedes previous timestamp {last}")
    return float(value)


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection stats for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _check_positive(rate_per_s, "rate_per_s")
        self.capacity = _check_positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last request."""
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to spend ``cost`` tokens at ``timestamp``."""
        cost = _check_positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        now = _check_timestamp(timestamp, self._last)
        if self._last is not None:
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s``. The estimated
    usage at time ``t`` is ``previous * (1 - elapsed / window_s) + current``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _check_positive(limit, "limit")
        self.window_s = _check_positive(window_s, "window_s")
        self._index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._index is None or index > self._index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._index + 1:
            self._previous = self._current
            self._current = 0.0
        self._index = index

    def _elapsed_fraction(self, now: float) -> float:
        assert self._index is not None
        elapsed = now - self._index * self.window_s
        return min(1.0, max(0.0, elapsed / self.window_s))

    def _estimate(self, now: float) -> float:
        weight = 1.0 - self._elapsed_fraction(now)
        return self._previous * weight + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._index is not None
        window_start = self._index * self.window_s
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # Wait in this window until the previous window's weight decays.
            fraction = 1.0 - headroom / self._previous
            return max(0.0, window_start + fraction * self.window_s - now)
        # Wait for the next window, where this window's count becomes the
        # decaying previous count. ``cost <= limit`` keeps fraction in [0, 1].
        fraction = 1.0 - (self.limit - cost) / self._current
        return window_start + (1.0 + fraction) * self.window_s - now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to record ``cost`` requests at ``timestamp``."""
        cost = _check_positive(cost, "cost")
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        now = _check_timestamp(timestamp, self._last)
        self._last = now
        self._advance(now)

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now, cost), remaining)


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate(limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the outcome.

    The whole trace is validated before any request is applied, so an invalid
    trace raises :class:`ValueError` without mutating the limiter.
    """
    _check_positive(cost, "cost")
    last: float | None = None
    for timestamp in timestamps:
        last = _check_timestamp(timestamp, last)

    decisions = tuple(limiter.request(t, cost) for t in timestamps)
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
