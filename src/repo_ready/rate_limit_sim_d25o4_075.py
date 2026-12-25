"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds) passed
by the caller; nothing reads the wall clock, so replaying the same trace always
produces the same decisions.  Only the standard library is used.

``TokenBucket`` starts full and refills continuously at ``rate_per_s`` up to
``capacity``.  ``SlidingWindowCounter`` uses the classic two-window
approximation: the previous fixed window's count is weighted by how much of it
still overlaps the sliding window ending at the request time.

``simulate`` replays a (possibly bursty) trace of timestamps through a limiter
and returns per-request :class:`Decision` records plus aggregate rejection
statistics.  Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any state is changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance absorbing float rounding (e.g. ``0.3 - 0.2`` seconds of refill) so
# that a request arriving exactly at its advertised retry time is allowed.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: ``remaining`` is the quota left afterwards."""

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


class Limiter(Protocol):
    last_timestamp: float | None

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision: ...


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


class TokenBucket:
    """Token bucket holding at most ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self.tokens = self.capacity
        self.last_timestamp: float | None = None

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(now)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        if self.last_timestamp is not None:
            if now < self.last_timestamp:
                raise ValueError(f"timestamp {now} precedes previous timestamp {self.last_timestamp}")
            elapsed = now - self.last_timestamp
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self.last_timestamp = now

        if self.tokens + EPSILON >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(now, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self.window_index: int | None = None
        self.previous_count = 0.0
        self.current_count = 0.0
        self.last_timestamp: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self.window_index is not None and index != self.window_index:
            self.previous_count = self.current_count if index == self.window_index + 1 else 0.0
            self.current_count = 0.0
        self.window_index = index

    def _estimate(self, fraction: float) -> float:
        return self.previous_count * (1.0 - fraction) + self.current_count

    def _retry_after(self, now: float, fraction: float, cost: float) -> float:
        window_start = self.window_index * self.window_s
        # Option 1: wait for the previous window's weight to decay enough
        # within the current window.
        headroom = self.limit - self.current_count - cost
        if self.previous_count > 0 and headroom >= 0:
            needed = 1.0 - headroom / self.previous_count
            if fraction < needed < 1.0:
                return window_start + needed * self.window_s - now
        # Option 2: wait until the next window, where the current count
        # becomes the decaying previous count.
        needed_next = 0.0
        if self.current_count > 0:
            needed_next = max(0.0, 1.0 - (self.limit - cost) / self.current_count)
        return window_start + (1.0 + needed_next) * self.window_s - now

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(now)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        if self.last_timestamp is not None and now < self.last_timestamp:
            raise ValueError(f"timestamp {now} precedes previous timestamp {self.last_timestamp}")
        self.last_timestamp = now
        self._advance(now)

        fraction = now / self.window_s - self.window_index
        estimate = self._estimate(fraction)
        if estimate + cost <= self.limit + EPSILON:
            self.current_count += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = max(0.0, self._retry_after(now, fraction, cost))
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarize the decisions.

    The whole trace is validated (finite, non-decreasing) before the limiter is
    touched, so an invalid trace leaves the limiter state unchanged.
    """
    _require_positive("cost", cost)
    trace = [_require_timestamp(t) for t in timestamps]
    if trace and limiter.last_timestamp is not None and trace[0] < limiter.last_timestamp:
        raise ValueError(f"trace starts at {trace[0]} before limiter time {limiter.last_timestamp}")
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")

    decisions = tuple(limiter.try_acquire(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
