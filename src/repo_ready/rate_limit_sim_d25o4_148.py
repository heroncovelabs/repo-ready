"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven by explicit
float timestamps supplied by the caller (no wall-clock calls):

- :class:`TokenBucket`: holds up to ``capacity`` tokens, starts full and
  refills continuously at ``rate_per_s`` tokens per second.  A request that
  costs ``cost`` tokens is allowed when at least ``cost`` tokens are
  available; otherwise it is denied and nothing is consumed.
- :class:`SlidingWindowCounter`: allows at most ``limit`` requests in any
  window ``(t - window_s, t]``.  A denied request is not recorded.

Every ``try_acquire`` call returns a :class:`Decision` with the allow/deny
verdict, ``retry_after_s`` (0.0 when allowed, otherwise the seconds until the
request would be allowed), and ``remaining`` (tokens or slots left after the
decision).

:func:`simulate_token_bucket` and :func:`simulate_sliding_window` replay a
trace of timestamps through a fresh limiter and return a
:class:`SimulationResult` with per-request decisions and aggregate rejection
statistics.

Invalid parameters, non-finite or non-numeric timestamps and timestamps that
go backwards raise :class:`ValueError` (fail-closed).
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
    "simulate_sliding_window",
    "simulate_token_bucket",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 for allowed requests.  ``remaining`` is the
    tokens (bucket) or free slots (window) left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions of a replayed trace with aggregate stats."""

    decisions: tuple[Decision, ...]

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
        """Fraction of requests denied; 0.0 for an empty trace."""
        return self.rejected / self.total if self.total else 0.0


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    if previous is not None and number < previous:
        raise ValueError(
            f"timestamp {number} goes backwards (previous {previous})"
        )
    return number


class TokenBucket:
    """Token bucket limiter driven by explicit timestamps."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens as of the last processed timestamp (not refilled further)."""
        return self._tokens

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request of ``cost`` tokens arriving at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        needed = _positive(cost, "cost")
        if needed > self.capacity:
            raise ValueError(
                f"cost {needed} exceeds bucket capacity {self.capacity}"
            )
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(
                self.capacity, self._tokens + elapsed * self.rate_per_s
            )
        self._last = now
        if self._tokens >= needed:
            self._tokens -= needed
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (needed - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter limiter driven by explicit timestamps."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        self._last = now
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._events)))
        retry_after = self._events[0] + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def _replay(limiter_decide, timestamps: Iterable[float]) -> SimulationResult:
    try:
        items = iter(timestamps)
    except TypeError:
        raise ValueError(f"timestamps must be an iterable, got {timestamps!r}") from None
    return SimulationResult(tuple(limiter_decide(t) for t in items))


def simulate_token_bucket(
    rate_per_s: float, capacity: float, timestamps: Iterable[float]
) -> SimulationResult:
    """Replay ``timestamps`` (one request each) through a new token bucket."""
    bucket = TokenBucket(rate_per_s, capacity)
    return _replay(bucket.try_acquire, timestamps)


def simulate_sliding_window(
    limit: int, window_s: float, timestamps: Iterable[float]
) -> SimulationResult:
    """Replay ``timestamps`` (one request each) through a new sliding window."""
    counter = SlidingWindowCounter(limit, window_s)
    return _replay(counter.try_acquire, timestamps)
