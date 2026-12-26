"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven entirely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never consult
the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per allowed request, so bursts up to
  ``capacity`` are absorbed immediately.
* :class:`SlidingWindowCounter` keeps request counts for fixed windows aligned
  to multiples of ``window_s`` and estimates the sliding-window load as the
  current count plus the previous count weighted by the share of the previous
  window still inside the sliding window.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps raise ``ValueError`` before
any limiter state changes, so a bad input never yields an allow decision.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Tolerance absorbing float drift in refill arithmetic (e.g. 10 * 0.1 != 1.0).
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is 0.0 for allowed requests, otherwise the minimum wait
    after ``timestamp`` before the same request would be allowed.
    ``remaining`` is the capacity left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for one trace."""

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
    """Token-bucket limiter that starts full unless ``initial_tokens`` is given.

    Refill starts from the first request's timestamp.
    """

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
            if not math.isfinite(initial_tokens) or not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._last: float | None = None

    def check_timestamp(self, timestamp: float) -> float:
        """Validate ``timestamp`` against the last seen one without consuming it."""
        t = _timestamp(timestamp)
        if self._last is not None and t < self._last:
            raise ValueError("timestamps must be non-decreasing")
        return t

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` tokens at ``timestamp`` is allowed."""
        t = self.check_timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")

        if self._last is not None:
            elapsed = t - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = t

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def check_timestamp(self, timestamp: float) -> float:
        """Validate ``timestamp`` against the last seen one without consuming it."""
        t = _timestamp(timestamp)
        if self._last is not None and t < self._last:
            raise ValueError("timestamps must be non-decreasing")
        return t

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` units at ``timestamp`` is allowed."""
        t = self.check_timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")

        self._advance(t)
        self._last = t
        window_start = self._window_index * self.window_s
        fraction = (t - window_start) / self.window_s
        estimate = self._previous * (1.0 - fraction) + self._current

        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(t, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_at(window_start, cost) - t
        return Decision(t, False, max(0.0, retry_after), max(0.0, self.limit - estimate))

    def _advance(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_at(self, window_start: float, cost: float) -> float:
        """Earliest timestamp at which a request of ``cost`` would be allowed."""
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            # The previous window's weight decays enough within this window.
            return window_start + self.window_s * (1.0 - headroom / self._previous)
        # Wait for the next window, where the current count becomes "previous".
        next_start = window_start + self.window_s
        decay_needed = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return next_start + self.window_s * decay_needed


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Sequence[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and collect decisions.

    The whole trace is validated before any request is applied, so a
    non-monotonic or non-finite trace raises ``ValueError`` without mutating
    the limiter.
    """
    if isinstance(timestamps, (str, bytes)):
        raise ValueError("timestamps must be a sequence of numbers")
    trace = list(timestamps)
    if trace:
        previous = limiter.check_timestamp(trace[0])
        for value in trace[1:]:
            t = _timestamp(value)
            if t < previous:
                raise ValueError("timestamps must be non-decreasing")
            previous = t
    _positive("cost", cost)

    decisions = tuple(limiter.request(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
