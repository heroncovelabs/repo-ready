"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Pure standard library.  Both limiters are driven by explicit float timestamps
supplied by the caller; no wall-clock function is ever called, so every run is
reproducible.

- :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate`` tokens per second.  A request costing ``cost`` tokens is allowed
  when that many tokens are available; the bucket absorbs bursts up to
  ``capacity``.
- :class:`SlidingWindowCounter` allows at most ``limit`` allowed requests in any
  half-open window ``(t - window_s, t]``.  A request is allowed when fewer than
  ``limit`` allowed requests remain inside that window.

Each ``offer`` returns a :class:`Decision` with the allow/deny outcome, the
``retry_after_s`` until the request would be allowed (``0.0`` when allowed) and
the ``remaining`` quota after the decision.  :func:`simulate` runs a whole
trace and aggregates rejection statistics.

Invalid parameters, non-finite or negative timestamps, and timestamps that go
backwards raise :class:`ValueError`.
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

# Tolerance for float rounding when comparing token counts against a cost.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after the decision: tokens for a token
    bucket, free slots in the window for a sliding-window counter.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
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


def _non_negative(value: object, name: str) -> float:
    result = _number(value, name)
    if result < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return result


def _timestamp(value: object, last: float | None) -> float:
    now = _non_negative(value, "timestamp")
    if last is not None and now < last:
        raise ValueError(f"timestamps must be monotonic: {now} is before {last}")
    return now


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens/second, capped at ``capacity``.

    The bucket starts full unless ``initial`` is given.  Refill is measured from
    the timestamp of the previous ``offer``; the first offer does not refill.
    """

    def __init__(self, rate: float, capacity: float, initial: float | None = None) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        if initial is None:
            self._tokens = self.capacity
        else:
            self._tokens = _non_negative(initial, "initial")
            if self._tokens > self.capacity:
                raise ValueError(f"initial must not exceed capacity, got {initial!r}")
        self._last: float | None = None

    def offer(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request of ``cost`` tokens arriving at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        needed = _positive(cost, "cost")
        if needed > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        if self._last is not None:
            refilled = self._tokens + (now - self._last) * self.rate
            self._tokens = min(self.capacity, refilled)
        self._last = now

        if needed <= self._tokens + _EPSILON:
            self._tokens = max(0.0, self._tokens - needed)
            return Decision(now, True, 0.0, self._tokens)
        retry = (needed - self._tokens) / self.rate
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` allowed requests in any window of ``window_s`` seconds.

    A request at time ``t`` sees the allowed requests with timestamps in
    ``(t - window_s, t]``.  Denied requests are not recorded.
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
        """Decide one request arriving at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        self._last = now
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._events)))
        retry = self._events[0] + self.window_s - now
        return Decision(now, False, retry, 0.0)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float]
) -> SimulationResult:
    """Run every timestamp of ``trace`` through ``limiter`` in order.

    The whole trace is validated before the first request is offered, so a
    malformed or non-monotonic trace raises :class:`ValueError` without
    touching the limiter.  An empty trace yields zero counts and a rejection
    rate of ``0.0``.
    """
    timestamps = list(trace)
    last: float | None = None
    for raw in timestamps:
        last = _timestamp(raw, last)

    decisions = tuple(limiter.offer(raw) for raw in timestamps)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=rate,
    )
