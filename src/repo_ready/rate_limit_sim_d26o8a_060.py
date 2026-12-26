"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven entirely by
explicit float timestamps (seconds); no wall-clock calls are made:

- :class:`TokenBucket`: holds up to ``capacity`` tokens and refills at
  ``rate`` tokens per second.  A request costs one token.  A burst up to
  ``capacity`` is absorbed immediately; sustained traffic is limited to
  ``rate`` requests per second.
- :class:`SlidingWindowCounter`: allows at most ``limit`` requests in any
  trailing window of ``window_s`` seconds.  Timestamps older than the window
  are evicted, so the count is exact (a log-based sliding window).

Each limiter's :meth:`decide` returns a :class:`Decision` with the allow/deny
outcome, ``retry_after_s`` (seconds until the request would be allowed, 0.0
when allowed), and the remaining quota after the request.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns a :class:`SimulationResult` with the per-request decisions and
aggregate rejection statistics.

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
    """Outcome of one request.

    ``remaining`` is the quota left after this request (tokens for the bucket,
    free slots in the window for the counter), never negative.
    ``retry_after_s`` is 0.0 for allowed requests.
    """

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
    def allowed(self) -> int:
        return sum(1 for d in self.decisions if d.allowed)

    @property
    def rejected(self) -> int:
        return self.total - self.allowed

    @property
    def rejection_rate(self) -> float:
        """Fraction of requests rejected; 0.0 for an empty trace."""
        if self.total == 0:
            return 0.0
        return self.rejected / self.total

    @property
    def max_retry_after_s(self) -> float:
        """Largest retry-after among rejected requests; 0.0 if none."""
        waits = [d.retry_after_s for d in self.decisions if not d.allowed]
        return max(waits, default=0.0)


def _check_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _check_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return number


class _Clock:
    """Mixin enforcing finite, non-decreasing timestamps."""

    _last: float | None = None

    def _advance(self, timestamp: object) -> float:
        now = _check_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} follows {self._last!r}"
            )
        self._last = now
        return now


class TokenBucket(_Clock):
    """Token bucket with explicit-time refill.

    Starts full.  Each :meth:`decide` first refills by ``elapsed * rate``
    (capped at ``capacity``), then spends one token if available.  When denied,
    ``retry_after_s`` is the time until one full token has accumulated.
    """

    def __init__(self, rate: float, capacity: float, start: float = 0.0) -> None:
        self.rate = _check_positive("rate", rate)
        self.capacity = _check_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last = _check_timestamp(start)

    @property
    def tokens(self) -> float:
        """Tokens currently held (as of the last processed timestamp)."""
        return self._tokens

    def _refill(self, now: float) -> None:
        elapsed = now - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

    def decide(self, timestamp: float) -> Decision:
        """Process one request at ``timestamp`` and return its decision."""
        now = self._advance_bucket(timestamp)
        self._refill(now)
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return Decision(now, True, 0.0, self._tokens)
        retry = (1.0 - self._tokens) / self.rate
        return Decision(now, False, retry, self._tokens)

    def _advance_bucket(self, timestamp: object) -> float:
        now = _check_timestamp(timestamp)
        if now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} follows {self._last!r}"
            )
        return now


class SlidingWindowCounter(_Clock):
    """Exact sliding-window request counter.

    Allows at most ``limit`` requests whose timestamps lie in the half-open
    window ``(now - window_s, now]``.  When denied, ``retry_after_s`` is the
    time until the oldest counted request leaves the window.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _check_positive("window_s", window_s)
        self._events: deque[float] = deque()
        self._last = None

    def decide(self, timestamp: float) -> Decision:
        """Process one request at ``timestamp`` and return its decision."""
        now = self._advance(timestamp)
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            remaining = float(self.limit - len(self._events))
            return Decision(now, True, 0.0, remaining)
        retry = self._events[0] + self.window_s - now
        return Decision(now, False, retry, 0.0)


def simulate(limiter: TokenBucket | SlidingWindowCounter,
             timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and collect the decisions.

    Raises :class:`ValueError` for malformed or out-of-order timestamps.
    """
    return SimulationResult(tuple(limiter.decide(t) for t in timestamps))
