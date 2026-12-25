"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; a request is allowed when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current window's count.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request decisions plus aggregate rejection statistics.  Invalid
parameters and non-monotonic timestamps raise ``ValueError`` before any state
changes (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so a request retried exactly at
# ``timestamp + retry_after_s`` is allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the minimum wait after which the same request would be allowed,
    assuming no other requests arrive meanwhile.  ``remaining`` is the quota
    left after the decision (tokens for a bucket, estimated free slots for a
    sliding window).
    """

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
    """Tracks the last timestamp seen and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        timestamp = _require_timestamp(timestamp)
        if self._last is not None and timestamp < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = timestamp
        return timestamp


class TokenBucket:
    """Token bucket holding at most ``capacity`` tokens, refilled continuously.

    The bucket starts full at time ``start_s`` unless ``initial_tokens`` is
    given; requests before ``start_s`` are rejected as non-monotonic.
    """

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
        start_s: float = 0.0,
    ) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._clock = _MonotonicClock()
        self._last_refill = self._clock.advance(start_s)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        timestamp = self._clock.advance(timestamp)
        self._refill(timestamp)

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)

    def _refill(self, timestamp: float) -> None:
        elapsed = timestamp - self._last_refill
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = timestamp


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Windows are aligned to multiples of ``window_s``.  The estimated usage at
    time ``t`` is ``previous * (1 - elapsed / window_s) + current``, where
    ``elapsed`` is the time since the current window started.  Only allowed
    requests are counted.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        timestamp = self._clock.advance(timestamp)
        self._roll(timestamp)

        window_start = self._window_index * self.window_s
        fraction = (timestamp - window_start) / self.window_s
        estimate = self._previous * (1.0 - fraction) + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(timestamp, True, 0.0, remaining)
        retry_after = self._retry_at(window_start, cost) - timestamp
        return Decision(timestamp, False, max(0.0, retry_after), max(0.0, self.limit - estimate))

    def _roll(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is None:
            self._window_index = index
            return
        gap = index - self._window_index
        if gap == 1:
            self._previous, self._current = self._current, 0.0
        elif gap > 1:
            self._previous, self._current = 0.0, 0.0
        self._window_index = index

    def _retry_at(self, window_start: float, cost: float) -> float:
        """Earliest timestamp at which ``cost`` fits, absent other requests."""
        headroom = self.limit - cost - self._current
        if headroom >= 0 and self._previous > 0:
            # The previous window's weight decays within the current window.
            fraction = 1.0 - headroom / self._previous
            return window_start + fraction * self.window_s
        # Wait for the next window, where the current count becomes the
        # decaying previous count.
        fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return window_start + (1.0 + fraction) * self.window_s


def simulate(limiter: Limiter, trace: Iterable[float]) -> SimulationResult:
    """Replay request ``trace`` (non-decreasing timestamps) through ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = [_require_timestamp(value) for value in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.request(timestamp) for timestamp in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
