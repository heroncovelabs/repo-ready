"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations never consult the
wall clock and are fully reproducible:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``refill_rate_per_s``.  Bursts up to ``capacity`` are
  absorbed immediately; sustained traffic is limited to the refill rate.
* :class:`SlidingWindowCounter` approximates a rolling window by weighting the
  previous fixed window's count by how much of it still overlaps the rolling
  window, plus the current fixed window's count.

Denied requests consume nothing.  Every decision reports ``retry_after_s``,
the minimum wait after which the same request would be allowed (``0.0`` when
allowed), and ``remaining``, the capacity left after the decision.

:func:`simulate` replays a whole trace of timestamps and returns per-request
decisions plus aggregate rejection statistics.  Invalid parameters,
non-finite or decreasing timestamps fail closed with ``ValueError``; a trace
is validated in full before any request is applied, so a bad trace never
leaves a limiter partially advanced.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance for float comparisons so that waiting exactly ``retry_after_s``
# is always enough despite rounding in the refill arithmetic.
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
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _Limiter:
    """Shared timestamp bookkeeping: timestamps must be non-decreasing."""

    def __init__(self) -> None:
        self._last: float | None = None

    def _advance(self, timestamp: float) -> float:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket starting full with ``capacity`` tokens."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        super().__init__()
        self.capacity = _positive("capacity", capacity)
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity

    @property
    def tokens(self) -> float:
        """Tokens available as of the last request."""
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        previous = self._last
        now = self._advance(timestamp)
        if previous is not None:
            refill = (now - previous) * self.refill_rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.refill_rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s``.  The estimated
    usage at time ``t`` is ``previous * (1 - elapsed / window_s) + current``
    where ``elapsed`` is the time since the current fixed window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        assert self._window_index is not None
        elapsed = now - self._window_index * self.window_s
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        now = self._advance(timestamp)
        self._roll(now)
        usage = self._estimate(now)
        if usage + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - usage - cost))
        return Decision(now, False, self._retry_after(now, cost), max(0.0, self.limit - usage))

    def _retry_after(self, now: float, cost: float) -> float:
        """Smallest wait after which a request of ``cost`` would be allowed."""
        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        budget = self.limit - cost
        if self._current <= budget:
            # Allowed later in this window once the previous window decays.
            elapsed = self.window_s * (1.0 - (budget - self._current) / self._previous)
            return max(0.0, window_start + elapsed - now)
        # Must wait for the next window, where the current count decays.
        next_start = window_start + self.window_s
        elapsed = self.window_s * max(0.0, 1.0 - budget / self._current)
        return next_start + elapsed - now


def simulate(limiter: _Limiter, trace: Iterable[float]) -> SimulationResult:
    """Replay ``trace`` timestamps (cost 1 each) through ``limiter``."""
    timestamps = [_timestamp(value) for value in trace]
    previous = limiter._last
    for now in timestamps:
        if previous is not None and now < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = now
    decisions = tuple(limiter.request(now) for now in timestamps)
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
