"""Deterministic rate-limit simulators for API quotas.

Pure standard library and driven only by explicit float timestamps (seconds),
so the same trace always yields the same decisions.  Two limiters are provided:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate`` tokens per second.  A request costing ``cost`` tokens is allowed
  when that many tokens are available.  A full bucket absorbs a burst of up to
  ``capacity`` requests at once.
- :class:`SlidingWindowCounter`: allows at most ``limit`` accepted requests in
  any half-open window ``(t - window_s, t]``.  Accepted timestamps are counted
  exactly, so the retry hint is exact.

Each limiter returns a :class:`Decision` per request.  :func:`simulate_token_bucket`
and :func:`simulate_sliding_window` run a whole trace and return a
:class:`SimulationReport` with aggregate rejection statistics.

Invalid parameters, non-finite or negative timestamps, and timestamps that go
backwards raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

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
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` when allowed; otherwise the seconds from the
    request time until the request would be allowed.  ``remaining`` is the
    tokens (token bucket) or free slots (sliding window) left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...] = field(default_factory=tuple)
    total: int = 0
    allowed: int = 0
    denied: int = 0
    rejection_rate: float = 0.0


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(value: object, name: str) -> float:
    result = _number(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _timestamp(value: object, previous: float | None) -> float:
    result = _number(value, "timestamp")
    if result < 0:
        raise ValueError(f"timestamp must be non-negative, got {value!r}")
    if previous is not None and result < previous:
        raise ValueError(f"timestamps must be monotonic: {result!r} < {previous!r}")
    return result


class TokenBucket:
    """Token bucket starting full, refilled at ``rate`` tokens per second."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed request."""
        return self._tokens

    def _refill(self, timestamp: float) -> None:
        if self._last is None:
            self._last = timestamp
            return
        elapsed = timestamp - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = timestamp

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Process one request at ``timestamp`` costing ``cost`` tokens."""
        now = _timestamp(timestamp, self._last)
        cost = _positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        self._refill(now)
        if self._tokens + 1e-12 >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry = (cost - self._tokens) / self.rate
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` accepted requests in any window of ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._accepted: deque[float] = deque()
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        """Process one request at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        self._last = now
        horizon = now - self.window_s
        while self._accepted and self._accepted[0] <= horizon:
            self._accepted.popleft()
        if len(self._accepted) < self.limit:
            self._accepted.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._accepted)))
        retry = self._accepted[0] + self.window_s - now
        return Decision(now, False, retry, 0.0)


def _report(decisions: list[Decision]) -> SimulationReport:
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationReport(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=rate,
    )


def simulate_token_bucket(
    timestamps: Iterable[float], *, rate: float, capacity: float, cost: float = 1.0
) -> SimulationReport:
    """Run a token bucket over a monotonic trace of request timestamps.

    An empty trace yields an empty report with a rejection rate of ``0.0``.
    Raises :class:`ValueError` for invalid parameters or a malformed trace.
    """
    bucket = TokenBucket(rate, capacity)
    _positive(cost, "cost")
    decisions = [bucket.request(ts, cost) for ts in timestamps]
    return _report(decisions)


def simulate_sliding_window(
    timestamps: Iterable[float], *, limit: int, window_s: float
) -> SimulationReport:
    """Run a sliding-window counter over a monotonic trace of request timestamps.

    An empty trace yields an empty report with a rejection rate of ``0.0``.
    Raises :class:`ValueError` for invalid parameters or a malformed trace.
    """
    counter = SlidingWindowCounter(limit, window_s)
    decisions = [counter.request(ts) for ts in timestamps]
    return _report(decisions)
