"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven entirely by
explicit float timestamps (no wall-clock reads):

- :class:`TokenBucket`: holds up to ``capacity`` tokens, starts full, refills
  continuously at ``rate`` tokens per second, and spends ``cost`` tokens per
  allowed request.  A full bucket absorbs a burst of up to ``capacity``
  requests at once.
- :class:`SlidingWindowCounter`: allows at most ``limit`` allowed requests in
  any trailing window of ``window_s`` seconds.  A request at time ``t`` sees
  the allowed requests with timestamps greater than ``t - window_s``.

Each ``request``/``consume`` call returns a :class:`Decision` with the
allow/deny outcome, ``retry_after_s`` (0.0 when allowed, otherwise the
seconds until the request would be allowed), and ``remaining`` (tokens or
window slots left after the decision).

:func:`simulate_token_bucket` and :func:`simulate_sliding_window` replay a
whole trace and return a :class:`SimulationReport` with aggregate rejection
statistics.

Invalid parameters, non-finite or non-numeric values, and timestamps that go
backwards raise :class:`ValueError` (fail-closed).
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
class SimulationReport:
    """Per-request decisions of a trace plus aggregate rejection stats."""

    decisions: tuple[Decision, ...]
    allowed: int
    denied: int
    rejection_rate: float


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _timestamp(value: object, previous: float | None) -> float:
    number = _finite(value, "timestamp")
    if previous is not None and number < previous:
        raise ValueError(f"timestamps must be monotonic: {number!r} < {previous!r}")
    return number


class TokenBucket:
    """Token bucket that starts full and refills at ``rate`` tokens/second."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def consume(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to spend ``cost`` tokens at ``timestamp``.

        ``cost`` must be positive and not exceed ``capacity``.  A denied
        request spends nothing but the refill up to ``timestamp`` is kept.
        """
        cost_value = _positive(cost, "cost")
        if cost_value > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        now = _timestamp(timestamp, self._last)
        if self._last is not None:
            refilled = self._tokens + (now - self._last) * self.rate
            self._tokens = min(self.capacity, refilled)
        self._last = now
        if self._tokens >= cost_value:
            self._tokens -= cost_value
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost_value - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` allowed requests in any trailing ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._allowed: deque[float] = deque()
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        """Process one request at ``timestamp`` and return its decision."""
        now = _timestamp(timestamp, self._last)
        self._last = now
        cutoff = now - self.window_s
        while self._allowed and self._allowed[0] <= cutoff:
            self._allowed.popleft()
        count = len(self._allowed)
        if count < self.limit:
            self._allowed.append(now)
            return Decision(now, True, 0.0, float(self.limit - count - 1))
        # The (count - limit)-th oldest allowed request must leave the window.
        blocker = self._allowed[count - self.limit]
        retry_after = blocker + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def _report(decisions: list[Decision]) -> SimulationReport:
    allowed = sum(1 for d in decisions if d.allowed)
    denied = len(decisions) - allowed
    rate = denied / len(decisions) if decisions else 0.0
    return SimulationReport(tuple(decisions), allowed, denied, rate)


def simulate_token_bucket(
    timestamps: Iterable[float], *, rate: float, capacity: float, cost: float = 1.0
) -> SimulationReport:
    """Replay a request trace through a :class:`TokenBucket`.

    Raises :class:`ValueError` for invalid parameters or a non-monotonic or
    malformed trace.  An empty trace yields an empty report.
    """
    bucket = TokenBucket(rate, capacity)
    _positive(cost, "cost")
    return _report([bucket.consume(ts, cost) for ts in timestamps])


def simulate_sliding_window(
    timestamps: Iterable[float], *, limit: int, window_s: float
) -> SimulationReport:
    """Replay a request trace through a :class:`SlidingWindowCounter`.

    Raises :class:`ValueError` for invalid parameters or a non-monotonic or
    malformed trace.  An empty trace yields an empty report.
    """
    counter = SlidingWindowCounter(limit, window_s)
    return _report([counter.request(ts) for ts in timestamps])
