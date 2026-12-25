"""Deterministic rate-limit simulators for API quotas.

Two limiters share one interface, ``request(timestamp, cost=1.0)``:

* :class:`TokenBucket` starts full, refills continuously at ``rate`` tokens
  per second and never holds more than ``capacity`` tokens.
* :class:`SlidingWindowCounter` counts admitted cost in fixed windows aligned
  to multiples of ``window_s`` and estimates usage as the current count plus
  the previous count weighted by how much of it the sliding window overlaps.

:func:`simulate` replays a request trace and returns a
:class:`SimulationReport` with one :class:`Decision` per request plus
aggregate rejection stats.

Time only comes from the caller's timestamps; the wall clock is never read.
Floats are interpreted as the decimal they print as and all accounting is
exact, so 0.7 s at 10 tokens/s refills exactly 7 tokens and no rounding error
accumulates over long traces.  Invalid input always raises ``ValueError``
before any limiter state changes.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Request:
    """One trace entry: when the request arrives and how much quota it costs."""

    timestamp: float
    cost: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _finite(self.timestamp, "timestamp"))
        object.__setattr__(self, "cost", _positive(self.cost, "cost"))


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 for allowed requests.  For denied ones it is the
    wait after which the same request succeeds if nothing else is admitted in
    the meantime, or ``math.inf`` if it can never succeed because its cost
    exceeds the whole quota.  ``remaining_tokens`` is the quota left after
    the decision.
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining_tokens: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe dict; an infinite ``retry_after_s`` is ``None``."""
        return {
            "timestamp": self.timestamp,
            "cost": self.cost,
            "allowed": self.allowed,
            "retry_after_s": _json_number(self.retry_after_s),
            "remaining_tokens": self.remaining_tokens,
        }


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions, in trace order, and aggregate rejection stats."""

    decisions: tuple[Decision, ...]
    total_requests: int
    allowed_requests: int
    rejected_requests: int
    rejection_rate: float
    longest_rejection_streak: int
    max_retry_after_s: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe dict; an infinite ``max_retry_after_s`` is ``None``."""
        return {
            "decisions": [decision.to_dict() for decision in self.decisions],
            "total_requests": self.total_requests,
            "allowed_requests": self.allowed_requests,
            "rejected_requests": self.rejected_requests,
            "rejection_rate": self.rejection_rate,
            "longest_rejection_streak": self.longest_rejection_streak,
            "max_retry_after_s": _json_number(self.max_retry_after_s),
        }


class _Limiter(ABC):
    """Validation, clock tracking and decision building for both limiters."""

    def __init__(self) -> None:
        self._last_timestamp: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request; denied requests consume no quota.

        Raises ``ValueError`` for a non-finite timestamp, a non-positive cost
        or a timestamp earlier than the previous request's.
        """
        return self._decide(Request(timestamp, cost))

    def _decide(self, request: Request) -> Decision:
        _check_order(self._last_timestamp, request.timestamp)
        now = _exact(request.timestamp)
        cost = _exact(request.cost)
        self._advance(now)
        self._last_timestamp = request.timestamp
        allowed = cost <= self._remaining(now)
        if allowed:
            self._consume(cost)
            retry_after = 0.0
        elif cost > self._quota():
            retry_after = math.inf
        else:
            retry_after = _wait_until(request.timestamp, self._ready_at(now, cost))
        return Decision(
            timestamp=request.timestamp,
            cost=request.cost,
            allowed=allowed,
            retry_after_s=retry_after,
            remaining_tokens=float(self._remaining(now)),
        )

    @abstractmethod
    def _quota(self) -> Fraction:
        """Largest cost that can ever be admitted."""

    @abstractmethod
    def _advance(self, now: Fraction) -> None:
        """Move the limiter state forward to ``now``."""

    @abstractmethod
    def _remaining(self, now: Fraction) -> Fraction:
        """Quota available at ``now``, the time last advanced to."""

    @abstractmethod
    def _consume(self, cost: Fraction) -> None:
        """Spend ``cost`` from the available quota."""

    @abstractmethod
    def _ready_at(self, now: Fraction, cost: Fraction) -> Fraction:
        """Earliest time a denied, satisfiable ``cost`` would be admitted."""


class TokenBucket(_Limiter):
    """Token bucket refilled at ``rate`` tokens/s, holding up to ``capacity``."""

    def __init__(self, *, rate: float, capacity: float) -> None:
        super().__init__()
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._rate = _exact(self.rate)
        self._capacity = _exact(self.capacity)
        self._tokens = self._capacity
        self._updated_at: Fraction | None = None

    def _quota(self) -> Fraction:
        return self._capacity

    def _advance(self, now: Fraction) -> None:
        if self._updated_at is not None:
            refill = (now - self._updated_at) * self._rate
            self._tokens = min(self._capacity, self._tokens + refill)
        self._updated_at = now

    def _remaining(self, now: Fraction) -> Fraction:
        return self._tokens

    def _consume(self, cost: Fraction) -> None:
        self._tokens -= cost

    def _ready_at(self, now: Fraction, cost: Fraction) -> Fraction:
        return now + (cost - self._tokens) / self._rate


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter admitting about ``capacity`` cost per ``window_s``."""

    def __init__(self, *, capacity: float, window_s: float) -> None:
        super().__init__()
        self.capacity = _positive(capacity, "capacity")
        self.window_s = _positive(window_s, "window_s")
        self._capacity = _exact(self.capacity)
        self._window = _exact(self.window_s)
        self._index: int | None = None
        self._previous = Fraction(0)
        self._current = Fraction(0)

    def _quota(self) -> Fraction:
        return self._capacity

    def _advance(self, now: Fraction) -> None:
        index = now // self._window
        if self._index is not None and index != self._index:
            adjacent = index == self._index + 1
            self._previous = self._current if adjacent else Fraction(0)
            self._current = Fraction(0)
        self._index = index

    def _remaining(self, now: Fraction) -> Fraction:
        overlap = 1 - (now % self._window) / self._window
        return self._capacity - self._current - self._previous * overlap

    def _consume(self, cost: Fraction) -> None:
        self._current += cost

    def _ready_at(self, now: Fraction, cost: Fraction) -> Fraction:
        window_start = now - now % self._window
        fading = self._previous
        headroom = self._capacity - self._current - cost
        if headroom < 0:
            # The current window alone blocks the request, so it has to
            # become the previous window and fade out in turn.
            window_start += self._window
            fading = self._current
            headroom = self._capacity - cost
        return window_start + self._window * (1 - headroom / fading)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[Request | float]
) -> SimulationReport:
    """Replay ``trace`` through ``limiter`` and report every decision.

    Trace entries are :class:`Request` objects or bare timestamps with a cost
    of 1.  Equal timestamps are allowed and model a burst.  The limiter keeps
    its state, so a longer trace can be replayed in chunks; use a new limiter
    for an independent run.

    The whole trace is validated first: ``ValueError`` is raised, with the
    limiter untouched, for invalid entries or timestamps that go backwards.
    Raises ``TypeError`` if ``limiter`` is not one of this module's limiters.
    """
    if not isinstance(limiter, _Limiter):
        raise TypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    requests = _validated_trace(trace, limiter._last_timestamp)
    decisions = tuple(limiter._decide(request) for request in requests)

    rejected = streak = longest_streak = 0
    for decision in decisions:
        streak = 0 if decision.allowed else streak + 1
        rejected += not decision.allowed
        longest_streak = max(longest_streak, streak)
    return SimulationReport(
        decisions=decisions,
        total_requests=len(decisions),
        allowed_requests=len(decisions) - rejected,
        rejected_requests=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        longest_rejection_streak=longest_streak,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )


def _validated_trace(trace: object, last: float | None) -> list[Request]:
    if isinstance(trace, (str, bytes)) or not isinstance(trace, Iterable):
        raise ValueError("trace must be an iterable of requests or timestamps")
    requests: list[Request] = []
    for entry in trace:
        request = entry if isinstance(entry, Request) else Request(entry)
        _check_order(last, request.timestamp)
        last = request.timestamp
        requests.append(request)
    return requests


def _check_order(last: float | None, timestamp: float) -> None:
    if last is not None and timestamp < last:
        raise ValueError(f"timestamps must not go backwards: {timestamp!r} after {last!r}")


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _exact(value: float) -> Fraction:
    """Return the decimal that ``value`` prints as, e.g. exactly 1/10 for 0.1."""
    return Fraction(repr(value))


def _wait_until(now: float, ready: Fraction) -> float:
    """Return a float wait such that ``now + wait`` is not before ``ready``.

    This is the nearest float to the exact wait unless adding it to ``now``
    would round to just before ``ready``; then it is nudged up.  Waits beyond
    the float range are ``math.inf``.
    """
    try:
        wait = float(ready - _exact(now))
        target = float(ready)
    except OverflowError:
        return math.inf
    arrival = now + wait
    if math.isinf(arrival) or _exact(arrival) >= ready:
        return wait
    while math.isfinite(target) and _exact(target) < ready:
        target = math.nextafter(target, math.inf)
    wait = target - now
    while now + wait < target:
        wait = math.nextafter(wait, math.inf)
    return wait


def _json_number(value: float) -> float | None:
    return value if math.isfinite(value) else None
