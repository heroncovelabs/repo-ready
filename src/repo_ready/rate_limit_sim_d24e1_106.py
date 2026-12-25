"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven by explicit
float timestamps supplied by the caller (no wall-clock access):

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate`` tokens per second.  A request costs one token.  A full bucket
  absorbs a burst of ``capacity`` requests at once.
- :class:`SlidingWindowCounter`: allows at most ``limit`` requests in any
  window of ``window_s`` seconds, counting the requests admitted in the
  trailing window.

:func:`simulate` replays a trace of request timestamps against a limiter and
returns per-request :class:`Decision` records plus :class:`SimulationStats`.

Timestamps must be finite, non-negative floats (ints are accepted) and must be
non-decreasing; a violation raises :class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


def _check_positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _check_time(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return number


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 for allowed requests; for denied requests it is
    the time in seconds until the request would be admitted if retried.
    ``remaining`` is the number of tokens (token bucket) or the remaining
    quota in the window (sliding window) after this request was processed.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts for one simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


class TokenBucket:
    """Continuously refilled token bucket with explicit timestamps.

    The bucket starts full with ``capacity`` tokens.  Each call to
    :meth:`try_acquire` first refills by ``(now - last) * rate`` tokens, capped
    at ``capacity``, then admits the request if at least ``cost`` tokens are
    available.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _check_positive(rate, "rate")
        self.capacity = _check_positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def _refill(self, now: float) -> None:
        now = _check_time(now, "timestamp")
        if self._last is not None:
            if now < self._last:
                raise ValueError(
                    f"timestamps must be non-decreasing: {now!r} < {self._last!r}"
                )
            self._tokens = min(
                self.capacity, self._tokens + (now - self._last) * self.rate
            )
        self._last = now

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Process a request of ``cost`` tokens at ``now``."""
        cost = _check_positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        self._refill(now)
        if self._tokens + 1e-12 >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(float(now), True, 0.0, self._tokens)
        # Not enough tokens: wait for the deficit to refill at `rate`.
        wait = (cost - self._tokens) / self.rate
        return Decision(float(now), False, wait, self._tokens)


class SlidingWindowCounter:
    """Sliding-window log counter: at most ``limit`` admits per ``window_s``.

    An admitted request at time ``t`` occupies a slot until ``t + window_s``.
    A request at ``now`` is admitted when fewer than ``limit`` slots are still
    occupied; otherwise ``retry_after_s`` is the time until the oldest occupied
    slot expires.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _check_positive(window_s, "window_s")
        self._admits: deque[float] = deque()
        self._last: float | None = None

    def _expire(self, now: float) -> None:
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last!r}"
            )
        self._last = now
        while self._admits and self._admits[0] + self.window_s <= now:
            self._admits.popleft()

    def try_acquire(self, now: float) -> Decision:
        """Process one request at ``now``."""
        now = _check_time(now, "timestamp")
        self._expire(now)
        if len(self._admits) < self.limit:
            self._admits.append(now)
            remaining = float(self.limit - len(self._admits))
            return Decision(now, True, 0.0, remaining)
        # Window full: the oldest admit must expire before a slot frees up.
        wait = self._admits[0] + self.window_s - now
        return Decision(now, False, wait, 0.0)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> tuple[list[Decision], SimulationStats]:
    """Replay ``timestamps`` through ``limiter`` and aggregate the outcomes.

    Timestamps must be non-decreasing; the first violation raises
    :class:`ValueError`.  Returns ``(decisions, stats)`` where ``decisions``
    has one entry per timestamp in trace order.
    """
    decisions: list[Decision] = []
    for ts in timestamps:
        if isinstance(limiter, TokenBucket):
            decisions.append(limiter.try_acquire(ts))
        elif isinstance(limiter, SlidingWindowCounter):
            decisions.append(limiter.try_acquire(ts))
        else:
            raise ValueError(f"unsupported limiter: {limiter!r}")
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rejection_rate = denied / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=rejection_rate,
        max_retry_after_s=max_retry,
    )
    return decisions, stats
