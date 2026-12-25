"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results are reproducible and
never depend on the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and lets a request through when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current window's count.

:func:`simulate` replays a request trace through either limiter and returns
per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic or non-finite timestamps fail closed with
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance absorbing float rounding in refill/decay arithmetic, so that e.g.
# ten refills of 0.1 tokens count as one whole token.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the minimum wait after ``timestamp`` until the same request would be
    allowed, assuming no other traffic.  ``remaining`` is the quota left after
    the decision (tokens for a bucket, request slots for a window).
    """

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


class TokenBucket:
    """Token bucket that starts full unless ``initial_tokens`` is given."""

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to spend ``cost`` tokens at ``timestamp``."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate_per_s)
        self._last = now

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to consume ``cost`` units of quota at ``timestamp``."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        window_start = self._window_index * self.window_s
        elapsed = now - window_start
        estimate = self._previous * (1.0 - elapsed / self.window_s) + self._current

        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Seconds until ``cost`` fits, assuming no further traffic."""
        if self._current + cost <= self.limit:
            # Fits within this window once the previous window decays enough:
            # previous * (1 - e / window) + current + cost <= limit.
            fraction = 1.0 - (self.limit - self._current - cost) / self._previous
            return max(0.0, fraction * self.window_s - elapsed)
        # Must wait for the next window, where the current count becomes the
        # decaying previous count: current * (1 - x / window) + cost <= limit.
        fraction = 1.0 - (self.limit - cost) / self._current
        return (self.window_s - elapsed) + fraction * self.window_s


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationResult:
    """Replay unit-cost requests at ``timestamps`` through ``limiter``.

    The whole trace is validated (finite, non-decreasing) before the limiter
    is touched, so an invalid trace leaves its state unchanged.
    """
    trace = [_timestamp(value) for value in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.request(now) for now in trace)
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
