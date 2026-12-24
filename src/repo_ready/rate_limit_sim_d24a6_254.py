"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so that simulations are reproducible and never consult
the wall clock:

- ``TokenBucket``: holds up to ``capacity`` tokens and refills continuously
  at ``rate_per_s``. A request is allowed when enough tokens are available.
- ``SlidingWindowCounter``: approximates a sliding window of ``window_s``
  seconds by weighting the previous fixed window's count by how much of it
  still overlaps the sliding window, plus the current window's count.

``simulate`` replays a trace of request timestamps through a limiter and
returns per-request decisions together with aggregate rejection statistics.

All parameters are validated fail-closed: non-positive or non-finite rates,
capacities, limits, windows and costs, as well as timestamps that go
backwards, raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so that retrying exactly at ``t + retry_after_s``
# is allowed.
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
    """Per-request decisions and aggregate stats for a replayed trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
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


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects ones that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        timestamp = _require_timestamp(timestamp)
        if self._last is not None and timestamp < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {timestamp!r} < {self._last!r}"
            )
        self._last = timestamp
        return timestamp


class TokenBucket:
    """Token bucket refilling continuously at ``rate_per_s`` up to ``capacity``."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(
                initial_tokens, (int, float)
            ):
                raise ValueError(f"initial_tokens must be a number, got {initial_tokens!r}")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity], got {initial_tokens!r}"
                )
            self._tokens = float(initial_tokens)
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        now = self._clock.advance(timestamp)
        if self._last_refill is not None:
            refill = (now - self._last_refill) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_refill = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after_s = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after_s, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, now: float) -> float:
        """Advance fixed windows to ``now`` and return elapsed time in the current one."""
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index
        return now - index * self.window_s

    def _weighted(self, elapsed: float) -> float:
        overlap = 1.0 - elapsed / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # Wait for the previous window's weight to decay within this window.
            target = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, target - elapsed)
        # Wait for the next window, where the current count becomes "previous".
        target = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return (self.window_s - elapsed) + max(0.0, target)

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        now = self._clock.advance(timestamp)
        elapsed = self._roll(now)

        weighted = self._weighted(elapsed)
        if weighted + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - weighted - cost)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - weighted)
        return Decision(now, False, self._retry_after(elapsed, cost), remaining)


def simulate(
    limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0
) -> SimulationResult:
    """Replay request ``timestamps`` through ``limiter`` and aggregate the outcome.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = [_require_timestamp(t) for t in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError(
                f"trace timestamps must be non-decreasing: {later!r} < {earlier!r}"
            )
    _require_positive("cost", cost)

    decisions = tuple(limiter.acquire(t, cost) for t in trace)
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
