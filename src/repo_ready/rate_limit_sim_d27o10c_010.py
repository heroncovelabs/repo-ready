"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never read the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and absorbs bursts of up to ``capacity`` requests.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window ending at the request time.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request decisions plus aggregate rejection statistics.

All invalid input fails closed with :class:`ValueError`: non-positive or
non-finite rates, capacities, limits, windows and costs, costs that could
never be admitted, and timestamps that go backwards.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float accumulation so that waiting exactly ``retry_after_s``
# is always enough to be admitted.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the minimum wait after which the same request would be allowed if no
    other requests arrive.  ``remaining`` is the capacity left after the
    decision (tokens for a bucket, request budget for a window counter).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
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


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _require_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket that starts full at the first request it sees."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    @property
    def tokens(self) -> float:
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be allowed")
        now = self._clock.advance(timestamp)
        if self._last_refill is not None:
            refill = (now - self._last_refill) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_refill = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed_fraction: float) -> float:
        return self._previous * (1.0 - elapsed_fraction) + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Earliest point in the current window where the decaying previous
        # count leaves room for ``cost``.
        room = self.limit - self._current - cost
        if room >= 0 and self._previous > 0:
            fraction = 1.0 - room / self._previous
            if fraction < 1.0:
                return max(0.0, fraction * self.window_s - elapsed)
        # Otherwise wait for the next window, where the current count decays.
        to_next = self.window_s - elapsed
        fraction = 1.0 - (self.limit - cost) / self._current if self._current > 0 else 0.0
        return to_next + max(0.0, fraction) * self.window_s

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be allowed")
        now = self._clock.advance(timestamp)
        self._roll(now)
        elapsed = now - self._window_index * self.window_s
        estimate = self._estimate(elapsed / self.window_s)

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(elapsed, cost), remaining)


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` timestamps through ``limiter`` and summarise the outcome.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = [_require_timestamp(t) for t in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    _require_positive("cost", cost)

    decisions = tuple(limiter.request(t, cost) for t in timestamps)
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
