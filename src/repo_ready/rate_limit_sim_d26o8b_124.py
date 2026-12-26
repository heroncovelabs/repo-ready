"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven by explicit
float timestamps (seconds) supplied by the caller; no wall-clock is read:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate`` tokens per second.  It starts full, so a burst of up to
  ``capacity`` requests is absorbed immediately.
- :class:`SlidingWindowCounter`: allows at most ``limit`` allowed requests in
  any window ``(t - window_s, t]``.

Each limiter returns a :class:`Decision` per request with ``allowed``,
``retry_after_s`` (0.0 when allowed, otherwise the seconds until the request
would be allowed, assuming no other allowed requests) and ``remaining``
(whole tokens or free slots left after the decision, floored for the bucket).

:func:`simulate_token_bucket` and :func:`simulate_sliding_window` run a whole
trace of non-decreasing timestamps and aggregate :class:`SimulationStats`.

Every invalid parameter, non-finite timestamp or out-of-order timestamp raises
:class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_sliding_window",
    "simulate_token_bucket",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts over a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _timestamp(value: object, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be a finite number, got {value!r}")
    if previous is not None and number < previous:
        raise ValueError(
            f"timestamps must be non-decreasing: {number!r} follows {previous!r}"
        )
    return number


class TokenBucket:
    """Token bucket limiter with continuous refill.

    The bucket starts full with ``capacity`` tokens.  At each request the
    tokens are refilled by ``(t - last) * rate`` (capped at ``capacity``), then
    the request consumes ``cost`` tokens if available.  A denied request does
    not consume tokens.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens currently held, as of the last processed request."""
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Process a request of ``cost`` tokens at ``timestamp``.

        Raises :class:`ValueError` for a non-finite or out-of-order timestamp,
        a non-positive cost, or a cost larger than ``capacity`` (which could
        never be granted).
        """
        now = _timestamp(timestamp, self._last)
        needed = _positive(cost, "cost")
        if needed > self.capacity:
            raise ValueError(
                f"cost {needed!r} exceeds bucket capacity {self.capacity!r}"
            )
        if self._last is None:
            self._last = now
        else:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._last = now
        if self._tokens >= needed:
            self._tokens -= needed
            return Decision(now, True, 0.0, math.floor(self._tokens))
        retry_after = (needed - self._tokens) / self.rate
        return Decision(now, False, retry_after, math.floor(self._tokens))

class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    A request at ``t`` is allowed when fewer than ``limit`` allowed requests
    lie in ``(t - window_s, t]``.  Denied requests are not recorded.  When
    denied, ``retry_after_s`` is the time until the oldest recorded request
    leaves the window.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = _positive_int(limit, "limit")
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        """Process one request at ``timestamp``.

        Raises :class:`ValueError` for a non-finite or out-of-order timestamp.
        """
        now = _timestamp(timestamp, self._last)
        self._last = now
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            remaining = self.limit - len(self._events)
            return Decision(now, True, 0.0, float(remaining))
        retry_after = self._events[0] + self.window_s - now
        return Decision(now, False, max(0.0, retry_after), 0.0)


def _result(decisions: list[Decision]) -> SimulationResult:
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    stats = SimulationStats(total, allowed, rejected, rate)
    return SimulationResult(tuple(decisions), stats)


def simulate_token_bucket(
    timestamps: Iterable[float], *, rate: float, capacity: float
) -> SimulationResult:
    """Run a token bucket over a trace of non-decreasing ``timestamps``.

    An empty trace is valid and yields zero counts with a rejection rate of 0.0.
    Raises :class:`ValueError` for invalid parameters or trace values.
    """
    bucket = TokenBucket(rate, capacity)
    decisions: list[Decision] = []
    previous: float | None = None
    for raw in timestamps:
        now = _timestamp(raw, previous)
        previous = now
        decisions.append(bucket.request(now))
    return _result(decisions)


def simulate_sliding_window(
    timestamps: Iterable[float], *, limit: int, window_s: float
) -> SimulationResult:
    """Run a sliding-window counter over a trace of non-decreasing ``timestamps``.

    An empty trace is valid and yields zero counts with a rejection rate of 0.0.
    Raises :class:`ValueError` for invalid parameters or trace values.
    """
    counter = SlidingWindowCounter(limit, window_s)
    decisions: list[Decision] = []
    previous: float | None = None
    for raw in timestamps:
        now = _timestamp(raw, previous)
        previous = now
        decisions.append(counter.request(now))
    return _result(decisions)
