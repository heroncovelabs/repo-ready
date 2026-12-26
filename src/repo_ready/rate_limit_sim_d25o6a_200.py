"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven entirely by
explicit float timestamps (seconds on any monotonic clock chosen by the
caller); no wall-clock calls are made:

- :class:`TokenBucket`: holds up to ``capacity`` tokens and refills at
  ``rate`` tokens per second.  A request costing ``cost`` tokens is allowed
  when at least ``cost`` tokens are available; otherwise it is denied.
- :class:`SlidingWindowCounter`: allows at most ``limit`` requests in any
  window of ``window_s`` seconds, counting requests whose timestamp lies in
  the half-open interval ``(now - window_s, now]``.

Each limiter's ``allow(now)`` returns a :class:`Decision` carrying the
allow/deny outcome, ``retry_after_s`` (seconds until the request would be
allowed, ``0.0`` when allowed) and the remaining budget after the call.

:func:`simulate_trace` replays a bursty trace of ``(timestamp, cost)``
pairs through a limiter and aggregates :class:`TraceStats`.  Timestamps
must be finite, non-negative and non-decreasing; invalid input raises
:class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SlidingWindowCounter",
    "TokenBucket",
    "TraceStats",
    "simulate_trace",
]


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object, name: str = "now") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return number


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the budget left after the call: tokens for a token
    bucket, free slots in the window for a sliding-window counter.
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucket:
    """Token bucket with explicit timestamps.

    The bucket starts full.  Tokens accrue continuously at ``rate`` per
    second and never exceed ``capacity``.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive_finite(rate, "rate")
        self.capacity = _positive_finite(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens as of the last processed request (not refilled further)."""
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

    def allow(self, now: float, cost: float = 1.0) -> Decision:
        """Process a request at ``now`` costing ``cost`` tokens."""
        now = _timestamp(now)
        cost = _positive_finite(cost, "cost")
        if cost > self.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds bucket capacity {self.capacity!r}"
            )
        self._refill(now)
        if self._tokens + 1e-12 >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry = (cost - self._tokens) / self.rate
        return Decision(now, cost, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window log counter with explicit timestamps.

    Keeps the timestamps of accepted requests inside the window.  A denied
    request is not recorded.  ``retry_after_s`` for a denial is the time until
    the oldest accepted request leaves the window.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive_finite(window_s, "window_s")
        self._accepted: deque[float] = deque()
        self._last: float | None = None

    def _evict(self, now: float) -> None:
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last!r}"
            )
        self._last = now
        # Keep timestamps t with now - window_s < t, i.e. inside (now-W, now].
        while self._accepted and self._accepted[0] <= now - self.window_s:
            self._accepted.popleft()

    def allow(self, now: float) -> Decision:
        """Process a single-unit request at ``now``."""
        now = _timestamp(now)
        self._evict(now)
        if len(self._accepted) < self.limit:
            self._accepted.append(now)
            remaining = float(self.limit - len(self._accepted))
            return Decision(now, 1.0, True, 0.0, remaining)
        oldest = self._accepted[0]
        retry = oldest + self.window_s - now
        return Decision(now, 1.0, False, retry, 0.0)


@dataclass(frozen=True)
class TraceStats:
    """Aggregate result of replaying a trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float
    decisions: tuple[Decision, ...]


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[tuple[float, float]],
) -> TraceStats:
    """Replay ``(timestamp, cost)`` pairs through ``limiter``.

    For a :class:`SlidingWindowCounter` every request counts as one unit and
    the cost element must be ``1``.  Malformed entries, decreasing timestamps
    or an empty trace raise :class:`ValueError`.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ValueError(f"unsupported limiter: {limiter!r}")
    decisions: list[Decision] = []
    previous: float | None = None
    for index, entry in enumerate(trace):
        try:
            timestamp, cost = entry
        except (TypeError, ValueError):
            raise ValueError(
                f"trace entry {index} must be a (timestamp, cost) pair, got {entry!r}"
            ) from None
        timestamp = _timestamp(timestamp, f"trace[{index}] timestamp")
        if previous is not None and timestamp < previous:
            raise ValueError(
                f"trace timestamps must be non-decreasing at entry {index}: "
                f"{timestamp!r} < {previous!r}"
            )
        previous = timestamp
        if isinstance(limiter, TokenBucket):
            decisions.append(limiter.allow(timestamp, cost))
        else:
            if cost != 1:
                raise ValueError(
                    f"sliding-window trace entry {index} must have cost 1, got {cost!r}"
                )
            decisions.append(limiter.allow(timestamp))
    if not decisions:
        raise ValueError("trace must contain at least one request")
    allowed = sum(1 for d in decisions if d.allowed)
    denied = len(decisions) - allowed
    return TraceStats(
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions),
        max_retry_after_s=max(d.retry_after_s for d in decisions),
        decisions=tuple(decisions),
    )
