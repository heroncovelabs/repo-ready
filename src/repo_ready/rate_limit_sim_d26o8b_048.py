"""Deterministic rate-limit simulators for API quotas.

Pure standard library and free of wall-clock calls: every decision is driven
by explicit, caller-supplied float timestamps (seconds, non-decreasing).

- :class:`TokenBucket` refills continuously at ``rate_per_s`` tokens per
  second up to ``capacity`` tokens; each allowed request spends one token.
  The bucket starts with ``initial_tokens`` (default: full) at the first
  request's timestamp.  A denied request reports ``retry_after_s``, the time
  until one whole token is available again.
- :class:`SlidingWindowCounter` allows at most ``limit`` allowed requests in
  any window ``(t - window_s, t]``.  Denied requests are not recorded.  A
  denied request reports ``retry_after_s``, the time until the oldest counted
  request leaves the window.

:func:`simulate_trace` replays a trace of request timestamps through either
limiter and returns the per-request :class:`Decision` values together with
aggregate rejection statistics.  Malformed, empty-where-forbidden, non-finite
and non-monotonic inputs raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationReport",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]

# Tolerance absorbing float drift when comparing refilled tokens to one token.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``.

    ``remaining`` is the quota left after the decision (tokens for a bucket,
    free slots for a window).  ``retry_after_s`` is ``0.0`` when allowed.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions plus aggregate counts for one trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return number


def _check_order(previous: float | None, current: float) -> None:
    if previous is not None and current < previous:
        raise ValueError(
            f"timestamps must be non-decreasing: {current!r} follows {previous!r}"
        )


class TokenBucket:
    """Token bucket with continuous refill driven by explicit timestamps."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            start = _timestamp(initial_tokens)
            if start < 0 or start > self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity], got {initial_tokens!r}"
                )
            self._tokens = start
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        """Refill up to ``timestamp`` then spend one token if available."""
        now = _timestamp(timestamp)
        _check_order(self._last, now)
        if self._last is not None:
            refilled = self._tokens + (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last = now

        if self._tokens + _EPS >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)
        retry = (1.0 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` allowed requests in any ``window_s`` window."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        """Expire old requests, then record this one if the window has room."""
        now = _timestamp(timestamp)
        _check_order(self._last, now)
        self._last = now

        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._events)))
        retry = self._events[0] + self.window_s - now
        return Decision(now, False, retry, 0.0)


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
) -> SimulationReport:
    """Replay ``timestamps`` through ``limiter`` and aggregate the outcomes.

    The whole trace is validated before any request is processed, so a
    malformed trace leaves ``limiter`` untouched.  An empty trace yields zero
    counts and a ``rejection_rate`` of ``0.0``.
    """
    trace = [_timestamp(value) for value in timestamps]
    previous: float | None = None
    for value in trace:
        _check_order(previous, value)
        previous = value

    decisions = tuple(limiter.try_acquire(value) for value in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    denied = total - allowed
    rejection_rate = denied / total if total else 0.0
    return SimulationReport(decisions, total, allowed, denied, rejection_rate)
