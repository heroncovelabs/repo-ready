"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds) passed
by the caller; no wall clock is ever consulted, so replaying the same trace
always yields the same decisions.

``TokenBucket`` holds up to ``capacity`` tokens and refills continuously at
``rate_per_s``.  ``SlidingWindowCounter`` approximates a rolling window of
``window_s`` seconds by weighting the previous fixed window's count by the
fraction of it still overlapping the rolling window.

``simulate`` replays a bursty trace against a limiter and returns per-request
decisions (allowed, ``retry_after_s``, remaining capacity) together with
aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any limiter state is touched.  Only the standard library
is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance absorbing float rounding in refill arithmetic (e.g. 0.1 * 3).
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
    """Per-request decisions plus aggregate rejection statistics."""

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
    """Tracks the last seen timestamp and rejects any that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _require_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now} precedes previous timestamp {self._last}")
        self._last = now
        return now


class TokenBucket:
    """Bucket of ``capacity`` tokens refilled continuously at ``rate_per_s``.

    The bucket starts full unless ``initial_tokens`` is given; refill is
    measured from the first request's timestamp.
    """

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError(f"initial_tokens must be a number, got {initial_tokens!r}")
            if not math.isfinite(initial_tokens) or not 0 <= initial_tokens <= self.capacity:
                raise ValueError(f"initial_tokens must be within [0, capacity], got {initial_tokens!r}")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._clock = _MonotonicClock()
        self._refilled_at: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        now = self._clock.advance(timestamp)
        if self._refilled_at is not None:
            elapsed = now - self._refilled_at
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._refilled_at = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Approximate rolling window allowing ``limit`` units per ``window_s``.

    The estimated usage at time ``t`` is
    ``previous_count * (1 - elapsed_fraction) + current_count`` where
    ``elapsed_fraction`` is how far ``t`` is into the current fixed window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index >= 2:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_after(self, now: float, cost: float) -> float:
        window_start = self._window_index * self.window_s
        # Still within the current window: wait for the previous window's
        # weight to decay enough.
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            fraction = 1.0 - headroom / self._previous
            return max(0.0, window_start + fraction * self.window_s - now)
        # Otherwise wait into the next window, where the current count becomes
        # the decaying previous count.
        fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return window_start + self.window_s + fraction * self.window_s - now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        now = self._clock.advance(timestamp)
        self._roll(now)

        fraction = (now - self._window_index * self.window_s) / self.window_s
        estimate = self._previous * (1.0 - fraction) + self._current
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(now, False, self._retry_after(now, cost), max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and summarize the outcome.

    The whole trace is validated up front, so a non-monotonic or non-finite
    timestamp raises ``ValueError`` before the limiter is touched.
    """
    _require_positive("cost", cost)
    clock = _MonotonicClock()
    for timestamp in timestamps:
        clock.advance(timestamp)

    decisions = tuple(limiter.request(timestamp, cost) for timestamp in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
