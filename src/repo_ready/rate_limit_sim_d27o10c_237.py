"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are driven entirely by explicit float
timestamps (seconds); no wall-clock time is ever read:

- :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``.  A request costing ``cost`` tokens is allowed when that many
  tokens are available, so up to ``capacity`` requests can be absorbed as a
  burst.
- :class:`SlidingWindowCounter` allows at most ``limit`` requests in any
  window of ``window_s`` seconds.  A request at time ``e`` counts against the
  window until time ``e + window_s`` is reached.

Every decision is a :class:`Decision` carrying ``allowed``, ``retry_after_s``
(0.0 when allowed, otherwise the seconds until the request would succeed) and
``remaining`` (tokens or request slots left after the decision).

:func:`simulate` replays a trace of timestamps through a limiter and returns a
:class:`SimulationResult` with the decisions and aggregate rejection stats.

Invalid parameters, non-finite or non-monotonic timestamps raise
:class:`ValueError` (fail-closed).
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
    """The outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions of a trace plus aggregate rejection stats."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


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
    result = _number(value, "timestamp")
    if last is not None and result < last:
        raise ValueError(
            f"timestamps must be non-decreasing: {result!r} is before {last!r}"
        )
    return result


class TokenBucket:
    """Token bucket with continuous refill, starting at ``initial_tokens``."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
        start_s: float = 0.0,
    ) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        if initial_tokens is None:
            initial_tokens = self.capacity
        tokens = _number(initial_tokens, "initial_tokens")
        if not 0 <= tokens <= self.capacity:
            raise ValueError(
                f"initial_tokens must be between 0 and capacity, got {initial_tokens!r}"
            )
        self._tokens = tokens
        self._last = _number(start_s, "start_s")

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Refill up to ``timestamp`` then try to take ``cost`` tokens."""
        cost = _positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        now = _timestamp(timestamp, self._last)
        self._tokens = min(
            self.capacity, self._tokens + (now - self._last) * self.rate_per_s
        )
        self._last = now
        if self._tokens >= cost:
            self._tokens -= cost
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` requests within any ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        """Evict expired requests up to ``timestamp`` then admit or deny."""
        now = _timestamp(timestamp, self._last)
        self._last = now
        events = self._events
        while events and now - events[0] >= self.window_s:
            events.popleft()
        if len(events) < self.limit:
            events.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(events)))
        retry_after = events[0] + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationResult:
    """Replay ``timestamps`` (non-decreasing request times) through ``limiter``.

    Raises :class:`ValueError` for a malformed or non-monotonic trace.
    """
    decisions = tuple(limiter.try_acquire(t) for t in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rejection_rate = rejected / total if total else 0.0
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejection_rate,
    )
