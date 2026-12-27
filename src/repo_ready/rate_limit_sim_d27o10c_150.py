"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller; no wall-clock calls are made:

* ``TokenBucket(rate, capacity)`` refills ``rate`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per allowed request.
* ``SlidingWindowCounter(limit, window_s)`` allows at most ``limit`` requests
  in any trailing window of ``window_s`` seconds.

``simulate`` replays a bursty trace of timestamps through a limiter and returns
per-request decisions plus aggregate rejection statistics.  Invalid parameters,
non-finite timestamps and non-monotonic traces raise ``ValueError`` (fail
closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at timestamp ``t``.

    ``retry_after_s`` is 0.0 when allowed, otherwise the earliest delay in
    seconds after which the same request would be allowed.  ``remaining`` is
    the quota left after the decision (tokens for a bucket, free slots for a
    window counter).
    """

    t: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for one trace."""

    decisions: tuple[Decision, ...] = field(default_factory=tuple)

    @property
    def total(self) -> int:
        return len(self.decisions)

    @property
    def allowed(self) -> int:
        return sum(1 for d in self.decisions if d.allowed)

    @property
    def rejected(self) -> int:
        return self.total - self.allowed

    @property
    def rejection_rate(self) -> float:
        return self.rejected / self.total if self.total else 0.0


def _finite_positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be a finite number")
    return number


class TokenBucket:
    """Token bucket with continuous refill driven by explicit timestamps."""

    def __init__(self, rate: float, capacity: float, initial: float | None = None) -> None:
        self.rate = _finite_positive(rate, "rate")
        self.capacity = _finite_positive(capacity, "capacity")
        if initial is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial, bool) or not isinstance(initial, (int, float)):
                raise ValueError("initial must be a finite number in [0, capacity]")
            start = float(initial)
            if not math.isfinite(start) or start < 0.0 or start > self.capacity:
                raise ValueError("initial must be a finite number in [0, capacity]")
            self._tokens = start
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def _refill(self, t: float) -> None:
        if self._last is None:
            self._last = t
            return
        if t < self._last:
            raise ValueError("timestamps must be monotonic non-decreasing")
        self._tokens = min(self.capacity, self._tokens + (t - self._last) * self.rate)
        self._last = t

    def acquire(self, t: float, cost: float = 1.0) -> Decision:
        """Process a request of ``cost`` tokens arriving at time ``t``."""
        now = _timestamp(t)
        spend = _finite_positive(cost, "cost")
        if spend > self.capacity:
            raise ValueError("cost must not exceed capacity")
        self._refill(now)
        if self._tokens + 1e-12 >= spend:
            self._tokens = max(0.0, self._tokens - spend)
            return Decision(now, True, 0.0, self._tokens)
        retry = (spend - self._tokens) / self.rate
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window log counter: at most ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _finite_positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def acquire(self, t: float) -> Decision:
        """Process one request arriving at time ``t``."""
        now = _timestamp(t)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be monotonic non-decreasing")
        self._last = now
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._events)))
        retry = self._events[0] + self.window_s - now
        return Decision(now, False, max(0.0, retry), 0.0)


def simulate(limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float],
             cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` (request timestamps) through ``limiter``.

    ``cost`` is only applied to ``TokenBucket`` limiters.  Timestamps must be
    finite and non-decreasing; a violation raises ``ValueError`` before the
    offending request is processed.
    """
    decisions: list[Decision] = []
    for t in trace:
        if isinstance(limiter, TokenBucket):
            decisions.append(limiter.acquire(t, cost))
        elif isinstance(limiter, SlidingWindowCounter):
            decisions.append(limiter.acquire(t))
        else:
            raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    return SimulationResult(tuple(decisions))
