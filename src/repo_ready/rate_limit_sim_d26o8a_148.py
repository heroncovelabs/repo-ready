"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are driven by explicit float timestamps
(seconds, any origin); no wall-clock time is ever read:

- :class:`TokenBucket` holds up to ``capacity`` tokens, starts full, and
  refills continuously at ``rate_per_s`` tokens per second.  A request costing
  ``cost`` tokens is allowed when that many tokens are available; a burst of
  up to ``capacity`` requests is therefore absorbed at once.
- :class:`SlidingWindowCounter` allows at most ``limit`` accepted requests in
  any window ``(t - window_s, t]``.  Denied requests are not recorded.

Each ``request`` returns a :class:`Decision` with the allow/deny outcome, the
``retry_after_s`` (0.0 when allowed; otherwise the earliest delay after which
the same request would be allowed, assuming no other accepted requests), and
the ``remaining`` budget after the decision.

:func:`simulate` replays a whole trace and returns a :class:`SimulationResult`
with per-request decisions and aggregate rejection statistics.

Invalid input fails closed with :class:`ValueError`: non-finite or non-positive
rates, capacities, windows, limits and costs, non-numeric values, and
timestamps that go backwards.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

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


def _timestamp(value: object, last: float | None) -> float:
    ts = _number(value, "timestamp")
    if last is not None and ts < last:
        raise ValueError(f"timestamps must be monotonic: {ts!r} is before {last!r}")
    return ts


class TokenBucket:
    """Token bucket with continuous refill driven by explicit timestamps."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed request."""
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Process one request of ``cost`` tokens at ``timestamp``.

        Raises :class:`ValueError` for a non-positive or non-finite ``cost``,
        a ``cost`` above ``capacity`` (it could never be allowed), or a
        timestamp earlier than the previous request.
        """
        ts = _timestamp(timestamp, self._last)
        amount = _positive(cost, "cost")
        if amount > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        if self._last is not None:
            refilled = self._tokens + (ts - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last = ts
        if self._tokens >= amount:
            self._tokens -= amount
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (amount - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` accepted requests per window."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        """Process one request at ``timestamp``.

        An accepted request at time ``t`` counts until ``t + window_s``.
        Raises :class:`ValueError` for a timestamp earlier than the previous
        request.
        """
        ts = _timestamp(timestamp, self._last)
        self._last = ts
        cutoff = ts - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(ts)
            return Decision(ts, True, 0.0, float(self.limit - len(self._events)))
        retry_after = self._events[0] + self.window_s - ts
        return Decision(ts, False, retry_after, float(self.limit - len(self._events)))


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and aggregate the outcomes.

    The whole trace is validated before any request is processed, so a bad
    trace leaves the limiter untouched.  Raises :class:`ValueError` for a
    non-numeric or non-finite timestamp, or a timestamp that goes backwards.
    """
    stamps = [_number(t, "timestamp") for t in timestamps]
    for earlier, later in zip(stamps, stamps[1:]):
        if later < earlier:
            raise ValueError(f"timestamps must be monotonic: {later!r} is before {earlier!r}")
    decisions = tuple(limiter.request(t) for t in stamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rejection_rate = rejected / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions), default=0.0)
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejection_rate,
        max_retry_after_s=max_retry,
    )
