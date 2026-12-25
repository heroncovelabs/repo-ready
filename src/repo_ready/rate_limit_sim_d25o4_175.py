"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven by explicit
float timestamps (seconds); no wall-clock calls are made:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate`` tokens per second.  Each allowed request consumes ``cost`` tokens.
  A full bucket absorbs a burst of ``capacity`` requests at once.
- :class:`SlidingWindowCounter`: allows at most ``limit`` requests within any
  trailing window of ``window_s`` seconds, tracked as the timestamps of
  admitted requests.

:func:`simulate` replays a trace of ``(timestamp, cost)`` requests through a
limiter and returns per-request :class:`Decision` objects plus aggregate
:class:`SimulationStats`.

Timestamps must be finite, non-negative and non-decreasing; violations raise
:class:`ValueError` (fail-closed).  A denied request does not consume quota.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


def _check_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _check_time(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return number


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` when allowed, otherwise the seconds from the
    request timestamp until it would be admitted.  ``remaining`` is the quota
    left after the decision (tokens for a bucket, free slots for a window).
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counters for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


class TokenBucket:
    """Token bucket with continuous refill driven by explicit timestamps."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _check_positive("rate", rate)
        self.capacity = _check_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def _refill(self, now: float) -> None:
        if self._last is None:
            self._last = now
            return
        if now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last!r}"
            )
        elapsed = now - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

    def request(self, now: float, cost: float = 1.0) -> Decision:
        """Admit or deny a request of ``cost`` tokens arriving at ``now``."""
        now = _check_time("timestamp", now)
        cost = _check_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds bucket capacity {self.capacity!r}"
            )
        self._refill(now)
        if self._tokens + 1e-12 >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` requests in any trailing ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _check_positive("window_s", window_s)
        self._admitted: deque[float] = deque()
        self._last: float | None = None

    def _evict(self, now: float) -> None:
        # Admitted timestamps at or before now - window_s no longer count.
        cutoff = now - self.window_s
        while self._admitted and self._admitted[0] <= cutoff:
            self._admitted.popleft()

    def request(self, now: float, cost: float = 1.0) -> Decision:
        """Admit or deny one request at ``now``; ``cost`` must be 1."""
        now = _check_time("timestamp", now)
        if cost != 1:
            raise ValueError(f"sliding window counts requests; cost must be 1, got {cost!r}")
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last!r}"
            )
        self._last = now
        self._evict(now)
        if len(self._admitted) < self.limit:
            self._admitted.append(now)
            remaining = float(self.limit - len(self._admitted))
            return Decision(now, 1.0, True, 0.0, remaining)
        # Full window: the oldest admitted request must age out first.
        retry_after = self._admitted[0] + self.window_s - now
        return Decision(now, 1.0, False, retry_after, 0.0)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[tuple[float, float]],
) -> tuple[list[Decision], SimulationStats]:
    """Replay ``(timestamp, cost)`` requests through ``limiter``.

    Returns the per-request decisions in trace order and aggregate stats.
    Raises :class:`ValueError` for malformed entries or non-monotonic
    timestamps.
    """
    decisions: list[Decision] = []
    previous: float | None = None
    for entry in trace:
        if not isinstance(entry, Sequence) or isinstance(entry, str) or len(entry) != 2:
            raise ValueError(f"trace entries must be (timestamp, cost) pairs, got {entry!r}")
        timestamp = _check_time("timestamp", entry[0])
        if previous is not None and timestamp < previous:
            raise ValueError(
                f"trace timestamps must be non-decreasing: {timestamp!r} < {previous!r}"
            )
        previous = timestamp
        decisions.append(limiter.request(timestamp, entry[1]))
    denied = sum(1 for d in decisions if not d.allowed)
    total = len(decisions)
    stats = SimulationStats(
        total=total,
        allowed=total - denied,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return decisions, stats
