"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are driven entirely by explicit float
timestamps supplied by the caller; no wall-clock time is ever read:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate_per_s`` tokens per second.  Each allowed request consumes one token,
  so a full bucket absorbs a burst of ``capacity`` requests.  The bucket starts
  with ``initial_tokens`` (default: full) at its first request, and refill is
  computed from the previous request timestamp.
- :class:`SlidingWindowCounter`: allows at most ``limit`` allowed requests in
  any window of ``window_s`` seconds.  A request at time ``t`` counts events in
  ``(t - window_s, t]``.  Denied requests are not recorded.

Every request returns a :class:`Decision` with ``allowed``, ``retry_after_s``
(seconds until the next request could be allowed; ``0.0`` when allowed) and
``remaining`` (tokens or slots left after the decision).  :func:`simulate`
runs a whole trace and aggregates :class:`TraceStats`.

Invalid parameters, non-finite or non-numeric timestamps, and timestamps that
move backwards raise :class:`ValueError`.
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
    "TraceStats",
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
class TraceStats:
    """Aggregate counts for a simulated trace; ``rejection_rate`` is 0.0 when empty."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions in trace order plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: TraceStats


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


def _check_timestamp(value: object, previous: float | None) -> float:
    timestamp = _number(value, "timestamp")
    if previous is not None and timestamp < previous:
        raise ValueError(
            f"timestamp {timestamp!r} is earlier than previous {previous!r}; "
            "trace timestamps must be monotonic"
        )
    return timestamp


class TokenBucket:
    """Token bucket with continuous refill, driven by explicit timestamps."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            initial = _number(initial_tokens, "initial_tokens")
            if initial < 0 or initial > self.capacity:
                raise ValueError(
                    f"initial_tokens must be between 0 and capacity {self.capacity!r}, "
                    f"got {initial_tokens!r}"
                )
            self._tokens = initial
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens as of the most recent request (before any later refill)."""
        return self._tokens

    @property
    def last_timestamp(self) -> float | None:
        """Timestamp of the most recent request, or ``None`` before the first."""
        return self._last

    def request(self, timestamp: float) -> Decision:
        """Refill up to ``timestamp`` and allow or deny one request."""
        now = _check_timestamp(timestamp, self._last)
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        """Timestamp of the most recent request, or ``None`` before the first."""
        return self._last

    def request(self, timestamp: float) -> Decision:
        """Evict expired events, then allow or deny one request."""
        now = _check_timestamp(timestamp, self._last)
        self._last = now
        while self._events and self._events[0] <= now - self.window_s:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._events)))
        retry_after = self._events[0] + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
) -> SimulationResult:
    """Run ``timestamps`` through ``limiter`` and aggregate the decisions.

    The whole trace is validated (numeric, finite, monotonic and not earlier
    than the limiter's previous request) before any request is applied, so a
    malformed trace leaves the limiter untouched.
    """
    values: list[float] = []
    previous = limiter.last_timestamp
    for raw in timestamps:
        value = _check_timestamp(raw, previous)
        values.append(value)
        previous = value

    decisions = tuple(limiter.request(value) for value in values)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    stats = TraceStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
    )
    return SimulationResult(decisions=decisions, stats=stats)
