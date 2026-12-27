"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller, so simulations never consult a wall clock
and always replay identically:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and admits a request when at least one token is available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, and admits a request while the estimate stays within ``limit``.

Each request costs one unit.  Denied requests consume nothing and report
``retry_after_s``: the shortest wait after which the same request would be
admitted if no other requests arrive in between.  :func:`simulate` replays a
whole trace and aggregates rejection statistics.

Invalid parameters, non-finite or decreasing timestamps raise ``ValueError``
before any state changes, so a bad input never yields an ``allowed`` decision.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance absorbing float rounding in refill/decay arithmetic, so that e.g.
# ten refills of 0.1 tokens are treated as one whole token.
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
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_positive(name: str, value: object) -> float:
    number = _check_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _check_capacity(name: str, value: object) -> float:
    number = _check_positive(name, value)
    if number < 1:
        raise ValueError(f"{name} must be at least 1 to admit any request")
    return number


class _MonotonicClock:
    """Tracks the last timestamp seen and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: object) -> float:
        now = _check_number("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token-bucket limiter; starts full unless ``initial_tokens`` is given.

    Refill is measured from the first request's timestamp onwards.
    """

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate_per_s = _check_positive("rate_per_s", rate_per_s)
        self.capacity = _check_capacity("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            tokens = _check_number("initial_tokens", initial_tokens)
            if not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def request(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        if self._last_refill is not None:
            refill = (now - self._last_refill) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_refill = now

        if self._tokens >= 1 - _EPS:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter admitting ``limit`` requests per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _check_capacity("limit", limit)
        self.window_s = _check_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0
            self._current = 0
        self._window_index = index

    def request(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        self._roll(now)
        elapsed = now - self._window_index * self.window_s
        weight = 1 - elapsed / self.window_s
        estimate = self._previous * weight + self._current

        if estimate + 1 <= self.limit + _EPS:
            self._current += 1
            remaining = max(0.0, self.limit - (estimate + 1))
            return Decision(now, True, 0.0, remaining)
        retry_after = self._retry_after(elapsed)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, elapsed: float) -> float:
        headroom = self.limit - 1
        if self._current <= headroom:
            # The previous window's weight decays enough within this window.
            wait = self.window_s * (1 - (headroom - self._current) / self._previous) - elapsed
            return max(0.0, wait)
        # Wait for the next window, where the current count becomes the
        # decaying previous count.
        offset = self.window_s * (1 - headroom / self._current)
        return (self.window_s - elapsed) + max(0.0, offset)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and aggregate the outcomes.

    The whole trace is validated as finite and non-decreasing before any
    request is applied, so an invalid trace leaves the limiter untouched.
    """
    trace = [_check_number("timestamp", t) for t in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.request(t) for t in trace)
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
