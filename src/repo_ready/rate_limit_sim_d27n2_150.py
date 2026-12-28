"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller; no wall-clock source is consulted and only the standard
library is used:

* ``TokenBucket`` refills ``rate_per_s`` tokens per second up to ``capacity``
  tokens.  Each request costs one token.  A full bucket absorbs a burst of up
  to ``capacity`` requests.
* ``SlidingWindowCounter`` keeps two fixed windows of ``window_s`` seconds.  The
  estimate for a request is ``previous * overlap + current`` where ``overlap``
  is the share of the previous window that still overlaps the sliding window.
  It admits at most ``limit`` requests per estimate.

``simulate`` runs a whole trace of request timestamps and returns per-request
decisions (allowed, ``retry_after_s``, ``remaining``) plus aggregate rejection
statistics.  Invalid parameters or non-monotonic / non-finite traces raise
``ValueError`` before any state is changed.

Comparisons tolerate float round-off of the order of one ulp of the timestamp
(scaled by the refill rate), so a request retried exactly ``retry_after_s``
later is admitted, including at large timestamps and with rates such as 0.3.
A denied request always reports a strictly positive ``retry_after_s``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real

__all__ = [
    "Decision",
    "RateLimitStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

_ABS_TOL = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: admitted or not, plus limiter state afterwards."""

    timestamp_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RateLimitStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    stats: RateLimitStats


def _check_positive_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite number greater than zero")
    return number


def _check_timestamp(value: object, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("timestamp must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    if previous is not None and number < previous:
        raise ValueError("timestamps must be monotonically non-decreasing")
    return number


def _time_slack(timestamp: float) -> float:
    """Round-off allowance in seconds for arithmetic on ``timestamp``."""
    return math.ulp(max(abs(timestamp), 1.0))


def _min_retry(timestamp: float) -> float:
    """Smallest retry value reported for a denied request."""
    return _time_slack(timestamp)


class TokenBucket:
    """Token bucket with explicit-timestamp refill.

    The bucket starts full.  Each admitted request consumes one token.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _check_positive_finite("rate_per_s", rate_per_s)
        self.capacity = _check_positive_finite("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed request."""
        return self._tokens

    def allow(self, timestamp: float) -> Decision:
        """Process one request arriving at ``timestamp`` seconds."""
        t = _check_timestamp(timestamp, self._last)
        if self._last is not None:
            elapsed = t - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = t

        tolerance = _ABS_TOL + 4.0 * self.rate_per_s * _time_slack(t)
        if self._tokens + tolerance >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(t, True, 0.0, self._tokens)

        deficit = 1.0 - self._tokens
        retry = max(deficit / self.rate_per_s, _min_retry(t))
        return Decision(t, False, retry, self._tokens)

    def simulate(self, trace: Iterable[float]) -> SimulationResult:
        """Run a trace of request timestamps through the bucket."""
        return _simulate(self, trace)


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be an integer greater than zero")
        self.limit = limit
        self.window_s = _check_positive_finite("window_s", window_s)
        self._index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def _roll(self, index: int) -> None:
        if self._index is None:
            self._index = index
            return
        if index > self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index

    def allow(self, timestamp: float) -> Decision:
        """Process one request arriving at ``timestamp`` seconds."""
        t = _check_timestamp(timestamp, self._last)
        self._last = t
        window = self.window_s
        index = math.floor(t / window)
        self._roll(index)

        start = index * window
        overlap_fraction = min(1.0, max(0.0, (t - start) / window))
        previous_share = self._previous * (1.0 - overlap_fraction)
        estimate = previous_share + self._current

        tolerance = _ABS_TOL + 4.0 * (self._previous + 1) * _time_slack(t) / window
        if estimate + 1.0 <= self.limit + tolerance:
            self._current += 1
            estimate += 1.0
            remaining = max(0.0, self.limit - estimate)
            return Decision(t, True, 0.0, remaining)

        remaining = max(0.0, self.limit - estimate)
        retry_at = self._next_admit_time(start, window)
        retry = max(retry_at - t, _min_retry(t))
        return Decision(t, False, retry, remaining)

    def _next_admit_time(self, start: float, window: float) -> float:
        """Earliest time at which the next request would be admitted."""
        room = self.limit - self._current - 1
        if self._previous > 0 and room >= 0:
            # Within the current window the estimate decays linearly; find the
            # overlap fraction at which previous * (1 - f) <= room.
            needed_fraction = 1.0 - room / self._previous
            if needed_fraction < 1.0:
                return start + needed_fraction * window
        if room >= 0:
            # Next window: the current count becomes the previous count, and it
            # is admissible at the window boundary.
            return start + window
        # Still over the limit in the next window; the window after that has
        # no previous count left.
        return start + 2.0 * window

    def simulate(self, trace: Iterable[float]) -> SimulationResult:
        """Run a trace of request timestamps through the counter."""
        return _simulate(self, trace)


def _simulate(limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float]) -> SimulationResult:
    timestamps: list[float] = []
    previous: float | None = limiter._last
    for raw in trace:
        previous = _check_timestamp(raw, previous)
        timestamps.append(previous)

    decisions = tuple(limiter.allow(t) for t in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationResult(decisions, RateLimitStats(total, allowed, denied, rate))


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float]
) -> SimulationResult:
    """Run ``trace`` (request timestamps in seconds) through ``limiter``."""
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    return limiter.simulate(trace)
