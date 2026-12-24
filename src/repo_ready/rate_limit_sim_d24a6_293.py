"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters model an API quota and are driven only by the timestamps (in
seconds) the caller passes in; no clock is ever read.  :func:`simulate_trace`
replays a bursty request trace through either one and returns every allow/deny
decision plus aggregate rejection statistics.

* :class:`TokenBucket` starts full, refills continuously at ``refill_rate``
  tokens per second and never holds more than ``capacity``.
* :class:`SlidingWindowCounter` counts admitted cost in fixed windows aligned
  to multiples of ``window_s`` and estimates the sliding total as
  ``previous * (1 - elapsed / window_s) + current``.

Arithmetic is exact: each number is read as the decimal it prints as, so ten
refills of ``0.1`` seconds add up to exactly one second.  A ``retry_after_s``
is rounded up, so retrying at ``timestamp + retry_after_s`` is admitted if no
other request is admitted first.  It is ``0.0`` for allowed requests and
``None`` when the cost exceeds the quota and can never be admitted.

Denied requests consume nothing.  Invalid parameters, costs, timestamps and
out-of-order traces raise ``ValueError`` without changing limiter state.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Request:
    """One traced request: when it arrives and how much quota it costs."""

    timestamp: float
    cost: float = 1


@dataclass(frozen=True)
class Decision:
    """The outcome of one request; ``remaining`` is the quota left after it."""

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float | None
    remaining: float

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "cost": self.cost,
            "allowed": self.allowed,
            "retry_after_s": self.retry_after_s,
            "remaining": self.remaining,
        }


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions and aggregate rejection statistics for a trace.

    ``max_retry_after_s`` covers only rejections that could succeed later;
    ``never_admissible`` counts the rest.
    """

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    rejected_cost: float
    never_admissible: int
    max_consecutive_rejections: int
    max_retry_after_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "decisions": [decision.to_dict() for decision in self.decisions],
            "total": self.total,
            "allowed": self.allowed,
            "rejected": self.rejected,
            "rejection_rate": self.rejection_rate,
            "rejected_cost": self.rejected_cost,
            "never_admissible": self.never_admissible,
            "max_consecutive_rejections": self.max_consecutive_rejections,
            "max_retry_after_s": self.max_retry_after_s,
        }


class _Limiter:
    """Shared input validation and clock ordering for both limiters."""

    _last: float | None = None

    def allow(self, timestamp: float, cost: float = 1) -> Decision:
        """Decide one request arriving at ``timestamp``, consuming on success.

        Timestamps must be finite and no earlier than the previous call's.
        """
        now = self._check_timestamp(timestamp, self._last)
        cost = self._check_cost(cost)
        self._last = now
        return self._decide(now, cost)

    @staticmethod
    def _check_timestamp(timestamp: object, last: float | None) -> float:
        now = _finite(timestamp, "timestamp")
        if last is not None and now < last:
            raise ValueError(f"timestamps must not decrease: {now!r} follows {last!r}")
        return now

    def _check_cost(self, cost: object) -> float:
        raise NotImplementedError

    def _decide(self, now: float, cost: float) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens, initially full."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self.capacity = _positive(capacity, "capacity")
        self.refill_rate = _positive(refill_rate, "refill_rate")
        self._tokens = _exact(self.capacity)
        self._updated: Fraction | None = None

    def _check_cost(self, cost: object) -> float:
        return _positive(cost, "cost")

    def _decide(self, now: float, cost: float) -> Decision:
        current = _exact(now)
        capacity = _exact(self.capacity)
        rate = _exact(self.refill_rate)
        if self._updated is not None:
            refilled = self._tokens + (current - self._updated) * rate
            self._tokens = min(capacity, refilled)
        self._updated = current

        need = _exact(cost)
        allowed = need <= self._tokens
        retry: float | None = 0.0
        if allowed:
            self._tokens -= need
        elif need > capacity:
            retry = None
        else:
            retry = _delay_until(now, current + (need - self._tokens) / rate)
        return Decision(now, cost, allowed, retry, float(self._tokens))


class SlidingWindowCounter(_Limiter):
    """Approximate sliding window admitting ``limit`` cost per ``window_s``.

    ``limit`` and request costs are whole numbers; ``remaining`` is the whole
    cost that would still be admitted at the same instant.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = _positive_int(limit, "limit")
        self.window_s = _positive(window_s, "window_s")
        self._index: int | None = None
        self._current = 0
        self._previous = 0

    def _check_cost(self, cost: object) -> int:
        return _positive_int(cost, "cost")

    def _decide(self, now: float, cost: int) -> Decision:
        window = _exact(self.window_s)
        index = math.floor(_exact(now) / window)
        if index != self._index:
            adjacent = self._index is not None and index == self._index + 1
            self._previous = self._current if adjacent else 0
            self._current = 0
            self._index = index

        start = index * window
        weight = 1 - (_exact(now) - start) / window
        used = self._previous * weight + self._current
        allowed = used + cost <= self.limit
        retry: float | None = 0.0
        if allowed:
            self._current += cost
            used += cost
        elif cost > self.limit:
            retry = None
        else:
            # Room is found either later in this window, as the previous one
            # decays, or in the next one, as the current count decays.
            slack = self.limit - cost - self._current
            if slack >= 0:
                ready = start + window * (1 - Fraction(slack, self._previous))
            else:
                ready = start + window * (2 - Fraction(self.limit - cost, self._current))
            retry = _delay_until(now, ready)
        return Decision(now, cost, allowed, retry, math.floor(self.limit - used))


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float | Request]
) -> SimulationReport:
    """Replay ``trace`` through ``limiter`` and report every decision.

    Items are bare timestamps (cost 1) or :class:`Request` instances, in
    non-decreasing time order; equal timestamps form a burst and are decided in
    trace order.  The whole trace is validated before any of it is applied, so
    a ``ValueError`` leaves the limiter untouched.  The limiter keeps its state
    afterwards, so a later trace continues where this one stopped.
    """
    requests: list[tuple[float, float]] = []
    last = limiter._last
    for item in trace:
        request = item if isinstance(item, Request) else Request(item)
        last = limiter._check_timestamp(request.timestamp, last)
        requests.append((last, limiter._check_cost(request.cost)))

    decisions = tuple(limiter.allow(now, cost) for now, cost in requests)
    denied = [decision for decision in decisions if not decision.allowed]
    streak = longest = 0
    for decision in decisions:
        streak = 0 if decision.allowed else streak + 1
        longest = max(longest, streak)
    return SimulationReport(
        decisions=decisions,
        total=len(decisions),
        allowed=len(decisions) - len(denied),
        rejected=len(denied),
        rejection_rate=len(denied) / len(decisions) if decisions else 0.0,
        rejected_cost=sum(decision.cost for decision in denied),
        never_admissible=sum(decision.retry_after_s is None for decision in denied),
        max_consecutive_rejections=longest,
        max_retry_after_s=max(
            (d.retry_after_s for d in denied if d.retry_after_s is not None), default=0.0
        ),
    )


def _exact(value: float) -> Fraction:
    """Return ``value`` as the exact decimal it prints as."""
    return Fraction(repr(value))


def _delay_until(now: float, ready: Fraction) -> float:
    """Return the float delay after ``now`` that reaches ``ready`` or later."""
    target = float(ready)
    while _exact(target) < ready:
        target = math.nextafter(target, math.inf)
    delay = target - now
    while now + delay < target:
        delay = math.nextafter(delay, math.inf)
    return delay


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value
