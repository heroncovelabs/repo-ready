"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied
float timestamps (seconds) so a simulation never reads the wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills them
  continuously at ``rate_per_s``.  A request is allowed when the bucket holds
  at least ``cost`` tokens; bursts up to ``capacity`` are absorbed at once.
* :class:`SlidingWindowCounter` allows ``limit`` units per ``window_s``.  It
  keeps counts for the current and previous fixed windows and estimates the
  sliding count as ``previous * (1 - elapsed_fraction) + current``.

Every request returns a :class:`Decision` with the allow/deny verdict, the
remaining quota and ``retry_after_s``: how long a denied request must wait
before the same request would be allowed.  :func:`simulate` replays a whole
trace and adds aggregate rejection stats in a :class:`SimulationReport`.

Invalid parameters and timestamps that go backwards raise ``ValueError``
before any state changes, so a bad trace never yields a partial result.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so that waiting exactly ``retry_after_s`` succeeds.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    decisions: tuple[Decision, ...]
    allowed: int
    rejected: int

    @property
    def total(self) -> int:
        return len(self.decisions)

    @property
    def rejection_rate(self) -> float:
        return self.rejected / self.total if self.decisions else 0.0

    @property
    def max_retry_after_s(self) -> float:
        return max((d.retry_after_s for d in self.decisions), default=0.0)


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


class _ClockedLimiter:
    """Shared timestamp and cost validation for the limiters."""

    _quota: float

    def __init__(self) -> None:
        self._last_timestamp: float | None = None

    def _check(self, timestamp: float, cost: float) -> tuple[float, float]:
        timestamp = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self._quota:
            raise ValueError(f"cost {cost} exceeds quota {self._quota}; it can never be allowed")
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError(
                f"timestamp {timestamp} is earlier than previous timestamp {self._last_timestamp}"
            )
        self._last_timestamp = timestamp
        return timestamp, cost


class TokenBucket(_ClockedLimiter):
    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._quota = self.capacity
        self._tokens = self.capacity

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        previous = self._last_timestamp
        timestamp, cost = self._check(timestamp, cost)
        if previous is not None:
            refill = (timestamp - previous) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        if self._tokens + EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter(_ClockedLimiter):
    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._quota = self.limit
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _advance(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _window_start(self) -> float:
        assert self._window_index is not None
        return self._window_index * self.window_s

    def _estimate(self, timestamp: float) -> float:
        fraction = (timestamp - self._window_start()) / self.window_s
        return self._previous * (1.0 - fraction) + self._current

    def _retry_after(self, timestamp: float, cost: float) -> float:
        if self._current + cost <= self.limit:
            # The previous window's weight decays enough within this window.
            start = self._window_start()
            weight = self._previous
            headroom = self.limit - cost - self._current
        else:
            # Wait for the next window, where the current count decays instead.
            start = self._window_start() + self.window_s
            weight = self._current
            headroom = self.limit - cost
        fraction = max(0.0, 1.0 - headroom / weight)
        return max(0.0, start + fraction * self.window_s - timestamp)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp, cost = self._check(timestamp, cost)
        self._advance(timestamp)
        estimate = self._estimate(timestamp)
        if estimate + cost <= self.limit + EPSILON:
            self._current += cost
            return Decision(timestamp, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(timestamp, cost)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationReport:
    """Replay request timestamps against ``limiter`` and summarize the outcome.

    The whole trace is validated before the first request so a non-monotonic
    or non-finite timestamp fails closed without mutating the limiter.
    """
    timestamps = [_require_timestamp(t) for t in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")
    _require_positive("cost", cost)
    decisions = tuple(limiter.request(t, cost) for t in timestamps)
    allowed = sum(d.allowed for d in decisions)
    return SimulationReport(decisions, allowed, len(decisions) - allowed)
