"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds); no
wall-clock calls are made, so a given trace always yields the same decisions.

``TokenBucket`` refills continuously at ``rate_per_s`` up to ``capacity`` and
admits a request when at least ``cost`` tokens are available.

``SlidingWindowCounter`` approximates a sliding window by weighting the
previous fixed window's count by the fraction of it still inside the sliding
window::

    estimate = previous_count * (1 - elapsed_in_window / window_s) + current_count

``simulate`` replays a non-decreasing trace of timestamps against a limiter and
returns per-request decisions plus aggregate rejection statistics.  Invalid
parameters and non-monotonic traces fail closed with ``ValueError`` before any
limiter state is touched.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Absolute tolerance absorbing float drift from incremental refills.
EPSILON = 1e-9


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


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


def _snap(value: float) -> float:
    """Round values within EPSILON of zero down to exactly zero."""
    return 0.0 if value <= EPSILON else value


class TokenBucket:
    """Continuously refilling token bucket."""

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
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
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")

        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, _snap(self._tokens))
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, _snap(self._tokens))


class SlidingWindowCounter:
    """Sliding-window counter approximation over fixed windows of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_start: float | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        window_start = math.floor(now / self.window_s) * self.window_s
        if self._window_start is None:
            self._window_start = window_start
            return
        if window_start == self._window_start:
            return
        if window_start - self._window_start == self.window_s:
            self._previous = self._current
        else:
            self._previous = 0.0
        self._current = 0.0
        self._window_start = window_start

    def _estimate(self, now: float) -> float:
        assert self._window_start is not None
        fraction = (now - self._window_start) / self.window_s
        return self._previous * (1.0 - fraction) + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_start is not None
        budget = self.limit - cost
        # Earliest point in the current window where the previous window's
        # weight has decayed enough.
        if self._previous > 0 and budget - self._current >= 0:
            fraction = 1.0 - (budget - self._current) / self._previous
            return max(0.0, self._window_start + fraction * self.window_s - now)
        # Otherwise wait for the next window, where the current count decays.
        next_start = self._window_start + self.window_s
        fraction = 0.0 if self._current <= budget else 1.0 - budget / self._current
        return next_start + fraction * self.window_s - now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, _snap(self.limit - estimate - cost))
        return Decision(
            now, False, self._retry_after(now, cost), _snap(self.limit - estimate)
        )


def simulate(limiter: Limiter, trace: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` against ``limiter`` and summarise the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    if isinstance(trace, (str, bytes)) or not isinstance(trace, Sequence):
        raise ValueError("trace must be a sequence of timestamps")
    _require_positive("cost", cost)
    timestamps = [_require_timestamp(t) for t in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.request(t, cost) for t in timestamps)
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
