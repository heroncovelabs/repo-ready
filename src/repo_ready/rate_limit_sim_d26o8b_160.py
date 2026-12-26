"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are driven entirely by explicit float
timestamps (seconds); no wall-clock call is ever made:

- :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate`` tokens per second.  A request costing ``cost`` tokens is allowed
  when at least ``cost`` tokens are available, which lets bursts up to
  ``capacity`` through while sustaining ``rate`` on average.
- :class:`SlidingWindowCounter` allows at most ``limit`` requests in any
  half-open window ``(t - window_s, t]``.  It keeps the timestamps of allowed
  requests that are still inside the window, so the count is exact.

:meth:`offer` returns a :class:`Decision` with the allow/deny verdict,
``retry_after_s`` (0.0 when allowed, otherwise the earliest delay after which
the same request would be allowed), and the ``remaining`` budget.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns a :class:`SimulationResult` with per-request decisions and aggregate
rejection statistics.

Timestamps must be finite and non-decreasing; violations raise
:class:`ValueError` (fail-closed).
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
    """Outcome of one request: verdict, retry delay and remaining budget."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics for one trace."""

    decisions: tuple[Decision, ...] = field(default_factory=tuple)

    @property
    def total(self) -> int:
        return len(self.decisions)

    @property
    def allowed_count(self) -> int:
        return sum(1 for d in self.decisions if d.allowed)

    @property
    def denied_count(self) -> int:
        return self.total - self.allowed_count

    @property
    def rejection_rate(self) -> float:
        """Denied share of all requests; 0.0 for an empty trace."""
        if not self.decisions:
            return 0.0
        return self.denied_count / self.total


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    if previous is not None and number < previous:
        raise ValueError(
            f"timestamps must be non-decreasing: {number!r} follows {previous!r}"
        )
    return number


def _cost(value: object, capacity: float) -> float:
    cost = _positive(value, "cost")
    if cost > capacity:
        raise ValueError(f"cost {cost!r} exceeds capacity {capacity!r}; can never be allowed")
    return cost


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens/s up to ``capacity`` tokens.

    The bucket starts full unless ``initial`` tokens are given (clamped to
    ``[0, capacity]``).  Timestamps passed to :meth:`offer` must be finite and
    non-decreasing.
    """

    def __init__(self, rate: float, capacity: float, initial: float | None = None) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        if initial is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial, bool) or not isinstance(initial, (int, float)):
                raise ValueError(f"initial must be a number, got {initial!r}")
            if not math.isfinite(float(initial)) or float(initial) < 0.0:
                raise ValueError(f"initial must be a finite non-negative number, got {initial!r}")
            self._tokens = min(float(initial), self.capacity)
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens as of the last processed timestamp."""
        return self._tokens

    def _refill(self, now: float) -> None:
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

    def offer(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Refill up to ``timestamp`` then allow or deny a request of ``cost``."""
        now = _timestamp(timestamp, self._last)
        request = _cost(cost, self.capacity)
        self._refill(now)
        if self._tokens + 1e-12 >= request:
            self._tokens = max(0.0, self._tokens - request)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (request - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` requests in any window ``(t - window_s, t]``.

    Only timestamps of allowed requests are counted.  Timestamps passed to
    :meth:`offer` must be finite and non-decreasing.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def _expire(self, now: float) -> None:
        while self._events and self._events[0] <= now - self.window_s:
            self._events.popleft()

    def offer(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Expire old events, then allow or deny one request at ``timestamp``.

        ``cost`` must be a whole number of requests (1 <= cost <= limit).
        """
        now = _timestamp(timestamp, self._last)
        self._last = now
        if isinstance(cost, bool) or not isinstance(cost, (int, float)):
            raise ValueError(f"cost must be a positive integer, got {cost!r}")
        if not float(cost).is_integer() or cost < 1 or cost > self.limit:
            raise ValueError(f"cost must be an integer in [1, {self.limit}], got {cost!r}")
        count = int(cost)
        self._expire(now)
        used = len(self._events)
        if used + count <= self.limit:
            self._events.extend([now] * count)
            return Decision(now, True, 0.0, float(self.limit - used - count))
        # The request fits once enough of the oldest events have expired.
        needed = used + count - self.limit
        release_at = self._events[needed - 1] + self.window_s
        retry_after = max(0.0, release_at - now)
        return Decision(now, False, retry_after, float(self.limit - used))


def simulate(limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float]) -> SimulationResult:
    """Replay request timestamps from ``trace`` through ``limiter``.

    Every request costs one unit.  Raises :class:`ValueError` for a
    non-finite or decreasing timestamp.
    """
    decisions = tuple(limiter.offer(t) for t in trace)
    return SimulationResult(decisions)
