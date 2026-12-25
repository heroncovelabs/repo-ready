"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Pure standard library.  Both limiters are driven by explicit float timestamps
(seconds on any monotonic clock chosen by the caller); nothing reads the wall
clock, so the same trace always yields the same decisions.

- :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate_per_s`` tokens per second.  A request costing ``cost`` tokens is
  allowed when that many tokens are available; the bucket therefore absorbs a
  burst of up to ``capacity`` requests and then admits traffic at the refill
  rate.
- :class:`SlidingWindowCounter` admits at most ``limit`` allowed requests in
  any window ``(t - window_s, t]``.  Denied requests are not counted.

Each ``offer`` returns a :class:`Decision` with the allow/deny outcome, the
``retry_after_s`` (0.0 when allowed, otherwise the earliest delay after which
the same request would be allowed, assuming no other allowed requests in the
meantime) and the ``remaining`` quota after the decision.

Timestamps must be finite and non-decreasing; invalid parameters, timestamps
or costs raise :class:`ValueError` before any state changes.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions in trace order plus aggregate stats."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def _positive(value: object, name: str) -> float:
    number = _number(value, name)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object, name: str = "timestamp") -> float:
    number = _number(value, name)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


class TokenBucket:
    """Token bucket refilling at ``rate_per_s`` up to ``capacity`` tokens.

    The bucket starts full unless ``initial_tokens`` is given (0 <= x <=
    capacity).  The first ``offer`` sets the time origin without refilling.
    """

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        *,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        if initial_tokens is None:
            initial_tokens = self.capacity
        tokens = _number(initial_tokens, "initial_tokens")
        if not math.isfinite(tokens) or tokens < 0 or tokens > self.capacity:
            raise ValueError(
                f"initial_tokens must be within [0, capacity={self.capacity}], got {initial_tokens!r}"
            )
        self._tokens = tokens
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp (no refill)."""
        return self._tokens

    def offer(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Process one request of ``cost`` tokens arriving at ``timestamp``.

        Raises :class:`ValueError` for a non-finite or decreasing timestamp,
        a non-positive cost, or a cost above ``capacity`` (it could never be
        admitted).
        """
        now = _timestamp(timestamp)
        needed = _positive(cost, "cost")
        if needed > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity}")
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now} is before previous timestamp {self._last}")

        tokens = self._tokens
        if self._last is not None:
            tokens = min(self.capacity, tokens + (now - self._last) * self.rate_per_s)
        self._last = now

        if tokens >= needed:
            tokens -= needed
            self._tokens = tokens
            return Decision(now, True, 0.0, tokens)

        self._tokens = tokens
        retry = (needed - tokens) / self.rate_per_s
        return Decision(now, False, retry, tokens)


class SlidingWindowCounter:
    """Admit at most ``limit`` allowed requests in any ``window_s`` span.

    A request at time ``t`` counts earlier allowed requests with timestamps in
    ``(t - window_s, t]``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def offer(self, timestamp: float) -> Decision:
        """Process one request arriving at ``timestamp``.

        Raises :class:`ValueError` for a non-finite or decreasing timestamp.
        """
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now} is before previous timestamp {self._last}")
        self._last = now

        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._events)))

        # The window is full, so it holds exactly ``limit`` events and the
        # oldest one is the first to leave it.
        retry = self._events[0] + self.window_s - now
        return Decision(now, False, retry, float(self.limit - len(self._events)))


def simulate_trace(limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]) -> SimulationResult:
    """Feed a non-decreasing trace of request timestamps through ``limiter``.

    An empty trace yields zero counts and a rejection rate of 0.0.  Raises
    :class:`ValueError` if any timestamp is non-finite or the trace decreases.
    """
    trace = [_timestamp(t) for t in timestamps]
    for previous, current in zip(trace, trace[1:]):
        if current < previous:
            raise ValueError(f"trace is not monotonic: {current} follows {previous}")

    decisions = tuple(limiter.offer(t) for t in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    stats = RejectionStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions=decisions, stats=stats)
