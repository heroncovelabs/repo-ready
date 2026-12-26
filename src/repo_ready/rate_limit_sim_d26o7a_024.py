"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller -- no wall-clock reads -- so a given trace
always yields the same decisions:

* :class:`TokenBucket` refills continuously at ``rate_per_s`` up to
  ``capacity`` tokens; each request consumes ``cost`` tokens.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by its overlap with the window ending at the
  request time and adding the current fixed window's count.

:func:`simulate` replays a trace of timestamps through a limiter and returns a
per-request :class:`Decision` plus aggregate rejection stats.  Invalid
parameters and non-monotonic or non-finite timestamps raise ``ValueError``
before any state is mutated (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding in refill arithmetic (e.g. 3 * 0.1).
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection stats for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def allow(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


class TokenBucket:
    """Continuous-refill token bucket; starts full unless told otherwise."""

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
                raise ValueError(
                    f"initial_tokens must be a number, got {initial_tokens!r}"
                )
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError(
                    "initial_tokens must be within [0, capacity], "
                    f"got {initial_tokens!r}"
                )
            self._tokens = float(initial_tokens)
        self._last: float | None = None

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamp {now!r} precedes previous timestamp {self._last!r}"
            )

        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s`` on the timestamp
    axis, so results depend only on the trace.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        elapsed = now - self._window_index * self.window_s
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        window_start = self._window_index * self.window_s
        budget = self.limit - cost
        if self._current <= budget:
            # Wait inside this window until the previous window's weight decays.
            elapsed = self.window_s * (1.0 - (budget - self._current) / self._previous)
            return max(0.0, window_start + elapsed - now)
        # The current window alone is too full: wait into the next window,
        # where the current count becomes the decaying previous count.
        elapsed = self.window_s * (1.0 - budget / self._current)
        return window_start + self.window_s + elapsed - now

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamp {now!r} precedes previous timestamp {self._last!r}"
            )
        self._last = now
        self._roll(now)

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now, cost), remaining)


def simulate(
    limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0
) -> SimulationResult:
    """Replay ``timestamps`` (non-decreasing seconds) through ``limiter``."""
    trace = [_require_timestamp(t) for t in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError(
                f"trace is not monotonic: {later!r} follows {earlier!r}"
            )
    _require_positive("cost", cost)

    decisions = tuple(limiter.allow(t, cost) for t in trace)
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
