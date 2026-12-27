"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Pure standard library.  Time is always an explicit float supplied by the
caller (seconds on any monotonic scale); nothing reads the wall clock, so a
trace replayed twice produces identical decisions.

- :class:`TokenBucket` refills ``rate`` tokens per second up to ``capacity``
  and admits a request of ``cost`` tokens when the bucket holds enough.  A
  full bucket absorbs a burst of up to ``capacity`` requests at once.
- :class:`SlidingWindowCounter` admits at most ``limit`` requests whose
  timestamps lie in the last ``window_s`` seconds (inclusive of the boundary
  ``now - window_s`` being outside the window).

Both limiters return a :class:`Decision` per request.  ``retry_after_s`` is
``0.0`` for allowed requests and the earliest delay after which the same
request would be admitted for denied ones.  :func:`simulate` replays a
monotonic trace and aggregates the decisions into a :class:`SimulationResult`.

Invalid parameters, non-finite or negative timestamps, and timestamps that go
backwards raise :class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: admission, retry delay and remaining quota."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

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
        """Fraction of requests denied; ``0.0`` for an empty trace."""
        return self.rejected / self.total if self.total else 0.0

    @property
    def max_retry_after_s(self) -> float:
        """Largest ``retry_after_s`` among denied requests; ``0.0`` if none."""
        return max((d.retry_after_s for d in self.decisions if not d.allowed), default=0.0)


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _positive(value: float, name: str) -> float:
    value = _finite(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return value


def _timestamp(value: float, previous: float | None) -> float:
    value = _finite(value, "timestamp")
    if value < 0:
        raise ValueError(f"timestamp must be >= 0, got {value!r}")
    if previous is not None and value < previous:
        raise ValueError(f"timestamps must be non-decreasing: {value!r} < {previous!r}")
    return value


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens/second, holding at most ``capacity``.

    The bucket starts full unless ``initial`` is given.  ``initial`` must lie in
    ``[0, capacity]``.
    """

    def __init__(self, rate: float, capacity: float, *, initial: float | None = None) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        if initial is None:
            initial = self.capacity
        initial = _finite(initial, "initial")
        if not 0 <= initial <= self.capacity:
            raise ValueError(f"initial must be within [0, capacity], got {initial!r}")
        self._tokens = initial
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens held after the most recent request (before any future refill)."""
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Refill up to ``timestamp`` then admit or deny a request of ``cost`` tokens.

        ``cost`` must be positive and no larger than ``capacity``; a request
        costing more than the bucket can ever hold is rejected with
        :class:`ValueError` rather than being silently denied forever.
        """
        now = _timestamp(timestamp, self._last)
        cost = _positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        if self._last is None:
            self._last = now
        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
        self._last = now
        if self._tokens + 1e-12 >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Admit at most ``limit`` requests in any trailing window of ``window_s`` seconds.

    A request at time ``t`` counts against requests with timestamps ``s`` where
    ``t - window_s < s <= t``.  Only admitted requests are recorded.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an int, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be > 0, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._admitted: deque[float] = deque()
        self._last: float | None = None

    def _evict(self, now: float) -> None:
        while self._admitted and self._admitted[0] <= now - self.window_s:
            self._admitted.popleft()

    def request(self, timestamp: float) -> Decision:
        """Admit or deny one request at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        self._last = now
        self._evict(now)
        if len(self._admitted) < self.limit:
            self._admitted.append(now)
            remaining = float(self.limit - len(self._admitted))
            return Decision(now, True, 0.0, remaining)
        # Denied: the oldest admitted request leaves the window first.
        retry_after = self._admitted[0] + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def simulate(limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float]) -> SimulationResult:
    """Replay ``trace`` (request timestamps) through ``limiter``.

    Timestamps must be finite, non-negative and non-decreasing; violations
    raise :class:`ValueError` before the offending request is applied.
    """
    decisions: list[Decision] = []
    for timestamp in trace:
        decisions.append(limiter.request(timestamp))
    return SimulationResult(tuple(decisions))
