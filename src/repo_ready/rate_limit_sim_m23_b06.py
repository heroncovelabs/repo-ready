"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller.  No wall-clock time is ever read, so results depend only
on the inputs.

``TokenBucket(rate_per_s, capacity, initial_tokens=None)``
    Tokens refill continuously at ``rate_per_s`` up to ``capacity``.  A request
    of ``cost`` tokens is allowed when enough tokens are available.

``SlidingWindowCounter(limit, window_s)``
    At most ``limit`` requests are allowed in any window of ``window_s`` seconds.
    An allowed request at time ``t`` counts until time ``t + window_s``.

Each ``try_acquire`` call returns a ``Decision`` with the allow/deny outcome,
``retry_after_s`` (0.0 when allowed) and the ``remaining`` quota after the
decision.  ``simulate_trace`` runs a whole trace of timestamps and aggregates
rejection statistics.

Invalid parameters, non-finite or non-numeric values and timestamps that go
backwards raise ``ValueError``.  Timestamps are validated for the whole trace
before any state is changed.  Error messages never echo input values.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: allow/deny, seconds to wait, quota left."""

    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions in trace order plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _positive_float(name: str, value: object) -> float:
    result = _finite_number(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _timestamp(value: object, last: float | None) -> float:
    now = _finite_number("timestamp", value)
    if last is not None and now < last:
        raise ValueError("timestamps must be monotonic non-decreasing")
    return now


class TokenBucket:
    """Token bucket limiter with continuous refill and explicit timestamps."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
        start_s: float = 0.0,
    ) -> None:
        self.rate = _positive_float("rate_per_s", rate_per_s)
        self.capacity = _positive_float("capacity", capacity)
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            tokens = _finite_number("initial_tokens", initial_tokens)
            if tokens < 0.0 or tokens > self.capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
            self._tokens = tokens
        # Refill is measured from ``start_s``, the time the bucket was created.
        self._last: float | None = _finite_number("start_s", start_s)

    @property
    def tokens(self) -> float:
        """Tokens as of the last observed timestamp (before any refill)."""
        return self._tokens

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Attempt to take ``cost`` tokens at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        needed = _positive_float("cost", cost)
        if needed > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None:
            self._tokens = min(
                self.capacity, self._tokens + (now - self._last) * self.rate
            )
        self._last = now
        if self._tokens + _EPS >= needed:
            self._tokens = max(0.0, self._tokens - needed)
            return Decision(allowed=True, retry_after_s=0.0, remaining=self._tokens)
        retry_after = (needed - self._tokens) / self.rate
        return Decision(allowed=False, retry_after_s=retry_after, remaining=self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive_float("window_s", window_s)
        self._events: deque[float] = deque()
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        """Attempt one request at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        self._last = now
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(
                allowed=True,
                retry_after_s=0.0,
                remaining=float(self.limit - len(self._events)),
            )
        retry_after = self._events[0] + self.window_s - now
        return Decision(
            allowed=False,
            retry_after_s=retry_after,
            remaining=float(self.limit - len(self._events)),
        )


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate_trace(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Run ``limiter`` over a trace of monotonic timestamps.

    The whole trace is validated before the limiter is touched, so a bad
    trace raises ``ValueError`` and leaves the limiter unchanged.
    """
    trace = list(timestamps)
    last = limiter._last
    for value in trace:
        last = _timestamp(value, last)

    decisions = tuple(limiter.try_acquire(value) for value in trace)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    rejection_rate = rejected / total if total else 0.0
    stats = RejectionStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejection_rate,
    )
    return SimulationResult(decisions=decisions, stats=stats)
