"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations never consult the
wall clock and always replay identically:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; a request is allowed when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the window
  ending at the request time.

:func:`simulate` replays a request trace against a limiter and returns the
per-request decisions together with aggregate rejection statistics.  Invalid
parameters and non-monotonic traces fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float drift so e.g. ten 0.1 s refills of 1 token/s yield a full token.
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
    denied: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None:
            if ts < self._last:
                raise ValueError("timestamps must be non-decreasing")
            refilled = self._tokens + (ts - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last = ts

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned to multiples of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self._last is not None and ts < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = ts
        self._advance(ts)

        window_start = self._window_index * self.window_s
        fraction = (ts - window_start) / self.window_s
        estimated = self._previous * (1.0 - fraction) + self._current

        if estimated + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(ts, True, 0.0, max(0.0, self.limit - estimated - cost))
        retry_after = self._retry_after(ts, window_start, fraction, cost)
        return Decision(ts, False, retry_after, max(0.0, self.limit - estimated))

    def _retry_after(self, ts: float, window_start: float, fraction: float, cost: float) -> float:
        # The estimate only falls as the previous window's weight decays, so
        # first look for the point within this window where the request fits.
        headroom = self.limit - self._current - cost
        if self._previous > 0 and headroom >= 0:
            needed = 1.0 - headroom / self._previous
            if needed < 1.0:
                return max(0.0, (needed - fraction) * self.window_s)
        # Otherwise wait for the next window, where the current count becomes
        # the decaying previous count and nothing has been counted yet.
        next_start = window_start + self.window_s
        needed = 0.0
        if self._current > 0:
            needed = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return next_start - ts + needed * self.window_s


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and summarise the decisions.

    The whole trace is validated before any request is issued, so a
    non-monotonic or non-finite trace leaves the limiter untouched.
    """
    trace = [_timestamp(ts) for ts in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("timestamps must be non-decreasing")
    _positive("cost", cost)

    decisions = tuple(limiter.request(ts, cost) for ts in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
