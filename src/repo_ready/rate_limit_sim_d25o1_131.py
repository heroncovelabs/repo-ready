"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller; no wall clock is ever consulted:

* ``TokenBucket`` holds up to ``capacity`` tokens and refills continuously at
  ``rate`` tokens per second.  A request costing ``cost`` tokens is allowed
  when at least that many tokens are available.
* ``SlidingWindowCounter`` keeps per-window counts for fixed windows of
  ``window_s`` seconds anchored at ``t = 0`` and estimates the load of the
  trailing window as ``previous * (1 - elapsed_fraction) + current``.  A
  request is allowed when that estimate plus its cost stays within ``limit``.

Every decision reports ``retry_after_s``: ``0.0`` when allowed, otherwise the
shortest wait after which the same request would be allowed, assuming no
other traffic.  ``simulate`` replays a whole trace and aggregates rejection
statistics.  Invalid parameters and non-monotonic timestamps raise
``ValueError`` before any state changes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Absorbs float rounding so that waiting exactly ``retry_after_s`` succeeds.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request against a limiter."""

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


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("timestamp must be a non-negative finite number")
    return float(value)


class TokenBucket:
    """Continuously refilling token bucket; starts full unless told otherwise."""

    def __init__(
        self,
        rate: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate = _require_positive("rate", rate)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not math.isfinite(initial_tokens) or not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last observed timestamp."""
        return self._tokens

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")

        if self._last is not None:
            refill = (now - self._last) * self.rate
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now

        if self._tokens + EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index = 0
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        elif index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        elapsed = now - self._window_index * self.window_s
        weight = 1.0 - elapsed / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        window_start = self._window_index * self.window_s
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            # The previous window's weight decays enough within this window.
            fraction = 1.0 - headroom / self._previous
            return max(0.0, window_start + fraction * self.window_s - now)
        # Wait for the next window, where the current count decays instead.
        next_start = window_start + self.window_s
        fraction = 1.0 - (self.limit - cost) / self._current if self._current > 0 else 0.0
        return next_start + max(0.0, fraction) * self.window_s - now

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")

        self._advance(now)
        self._last = now

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now, cost), remaining)


Limiter = TokenBucket | SlidingWindowCounter


def simulate(
    limiter: Limiter,
    timestamps: Sequence[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and aggregate the outcomes.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    _require_positive("cost", cost)
    previous = limiter.last_timestamp
    for value in timestamps:
        now = _require_timestamp(value)
        if previous is not None and now < previous:
            raise ValueError("timestamps must be non-decreasing")
        previous = now

    decisions = tuple(limiter.try_acquire(t, cost) for t in timestamps)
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
