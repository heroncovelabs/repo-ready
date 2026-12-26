"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven entirely by
explicit float timestamps supplied by the caller (no clock is ever read):

- :class:`TokenBucket`: tokens refill continuously at ``rate`` per second up to
  ``capacity``; a request spends ``cost`` tokens and is allowed when enough
  tokens are available.  A burst of up to ``capacity`` is absorbed at once.
- :class:`SlidingWindowCounter`: at most ``limit`` requests may be allowed in
  any half-open window ``(t - window_s, t]``.  Allowed request timestamps are
  kept in a deque, so the count is exact.

Each ``request(timestamp)`` returns a :class:`Decision` with the verdict, the
``retry_after_s`` (0.0 when allowed, otherwise the seconds until the request
would be allowed), and the ``remaining`` quota after the decision.

:func:`simulate_trace` replays a sequence of timestamps against a limiter and
returns a :class:`SimulationReport` with per-request decisions and aggregate
rejection statistics.

Invalid parameters, non-finite or non-numeric values, non-monotonic
timestamps and malformed traces raise :class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationReport",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]

# Tolerance absorbing floating-point drift in token refill arithmetic.
_TOKEN_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: verdict, wait before retrying and quota left."""

    allowed: bool
    timestamp: float
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions of a trace plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(value: object, name: str) -> float:
    result = _number(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _timestamp(value: object, name: str = "timestamp") -> float:
    return _number(value, name)


def _check_monotonic(timestamp: float, previous: float | None) -> None:
    if previous is not None and timestamp < previous:
        raise ValueError(
            f"timestamps must be non-decreasing: {timestamp!r} follows {previous!r}"
        )


class TokenBucket:
    """Token-bucket limiter with continuous refill and explicit timestamps."""

    def __init__(
        self,
        rate: float,
        capacity: float,
        *,
        initial_tokens: float | None = None,
        start: float = 0.0,
    ) -> None:
        """Create a bucket refilling ``rate`` tokens/s up to ``capacity``.

        ``initial_tokens`` defaults to a full bucket and must lie in
        ``[0, capacity]``.  ``start`` is the timestamp of the bucket's creation.
        """
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        if initial_tokens is None:
            tokens = self.capacity
        else:
            tokens = _number(initial_tokens, "initial_tokens")
            if tokens < 0 or tokens > self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity], got {initial_tokens!r}"
                )
        self._tokens = tokens
        self._last = _timestamp(start, "start")

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` tokens at ``timestamp`` is allowed."""
        now = _timestamp(timestamp)
        _check_monotonic(now, self._last)
        amount = _positive(cost, "cost")
        if amount > self.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds bucket capacity {self.capacity!r}"
            )
        self._tokens = min(
            self.capacity, self._tokens + (now - self._last) * self.rate
        )
        self._last = now
        if self._tokens + _TOKEN_EPSILON >= amount:
            self._tokens = max(0.0, self._tokens - amount)
            return Decision(True, now, 0.0, self._tokens)
        retry_after = (amount - self._tokens) / self.rate
        return Decision(False, now, retry_after, self._tokens)


class SlidingWindowCounter:
    """Exact sliding-window limiter: at most ``limit`` allows per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        """Allow ``limit`` requests in any window of ``window_s`` seconds.

        An allowed request at time ``t0`` counts for timestamps ``t`` with
        ``t - t0 < window_s``.
        """
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        """Decide whether a request at ``timestamp`` is allowed."""
        now = _timestamp(timestamp)
        _check_monotonic(now, self._last)
        self._last = now
        while self._events and now - self._events[0] >= self.window_s:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(True, now, 0.0, float(self.limit - len(self._events)))
        retry_after = self._events[0] + self.window_s - now
        return Decision(False, now, retry_after, 0.0)


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationReport:
    """Replay ``timestamps`` through ``limiter`` and aggregate the decisions.

    The whole trace is validated (numeric, finite, non-decreasing) before any
    request is applied.  An empty trace yields a report with zero counts and a
    rejection rate of ``0.0``.
    """
    trace = [_timestamp(value, "trace timestamp") for value in timestamps]
    previous: float | None = None
    for value in trace:
        _check_monotonic(value, previous)
        previous = value
    decisions = tuple(limiter.request(value) for value in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    return SimulationReport(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rate,
    )
