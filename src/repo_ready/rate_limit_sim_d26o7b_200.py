"""Deterministic rate-limit simulators for API quotas.

Two limiters share one interface, ``acquire(now, cost=1.0)``:

* :class:`TokenBucket` holds up to ``capacity`` tokens, refilled continuously
  at ``rate`` tokens per second.  It starts full, so a burst of ``capacity``
  is absorbed at once.
* :class:`SlidingWindowCounter` admits about ``limit`` units per ``window_s``
  seconds.  It counts admitted units in fixed windows aligned to timestamp 0
  and weights the previous window by how much of it the sliding window still
  overlaps.

:func:`simulate` replays a request trace through either limiter and returns
every :class:`Decision` plus aggregate :class:`RejectionStats`.

Time only comes from the caller's timestamps; no clock is ever read.  Floats
are interpreted as the decimal they print as (``0.1`` is exactly one tenth)
and state is kept as exact fractions, so refills never accumulate rounding
error.  All invalid input raises ``ValueError`` and leaves state unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Request:
    """One trace entry: when the request arrives and how many units it costs."""

    timestamp: float
    cost: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _finite(self.timestamp, "timestamp"))
        object.__setattr__(self, "cost", _positive(self.cost, "cost"))


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after the decision.  ``retry_after_s`` is
    0.0 when allowed; when denied, the same request is admitted at
    ``timestamp + retry_after_s`` if nothing else is admitted in between.  It
    is ``math.inf`` if that time is too large for a float.
    """

    timestamp: float
    cost: float
    allowed: bool
    remaining: float
    retry_after_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "cost": self.cost,
            "allowed": self.allowed,
            "remaining": self.remaining,
            "retry_after_s": self.retry_after_s,
        }


@dataclass(frozen=True)
class RejectionStats:
    """Aggregates over a trace; ``rejection_rate`` is 0.0 for an empty one."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "total": self.total,
            "allowed": self.allowed,
            "denied": self.denied,
            "rejection_rate": self.rejection_rate,
            "max_retry_after_s": self.max_retry_after_s,
        }


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions in trace order and their aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats

    def to_dict(self) -> dict[str, object]:
        return {
            "decisions": [decision.to_dict() for decision in self.decisions],
            "stats": self.stats.to_dict(),
        }


class _Limiter:
    """Validation and decision flow shared by both limiters."""

    def __init__(self, max_cost: float) -> None:
        self._max_cost = max_cost
        self._last: float | None = None

    def acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Decide a request of ``cost`` units arriving at ``now`` seconds.

        Raises ``ValueError`` if ``now`` is not finite or precedes an earlier
        request, or if ``cost`` is not positive or could never be admitted.
        """
        request = Request(now, cost)
        self._check(request, self._last)
        at, amount = _exact(request.timestamp), _exact(request.cost)
        self._advance(at)
        self._last = request.timestamp
        allowed = amount <= self._available(at)
        if allowed:
            self._consume(amount)
            retry_after = 0.0
        else:
            retry_after = _wait(request.timestamp, self._ready_at(at, amount))
        return Decision(
            timestamp=request.timestamp,
            cost=request.cost,
            allowed=allowed,
            remaining=_round_down(self._available(at)),
            retry_after_s=retry_after,
        )

    def _check(self, request: Request, previous: float | None) -> None:
        if previous is not None and request.timestamp < previous:
            raise ValueError(
                f"timestamps must be non-decreasing: {request.timestamp} follows {previous}"
            )
        if request.cost > self._max_cost:
            raise ValueError(f"cost {request.cost} exceeds the maximum of {self._max_cost}")

    def _advance(self, at: Fraction) -> None:
        """Bring state forward to time ``at``."""
        raise NotImplementedError

    def _available(self, at: Fraction) -> Fraction:
        """Return the quota available at the time last advanced to."""
        raise NotImplementedError

    def _consume(self, amount: Fraction) -> None:
        raise NotImplementedError

    def _ready_at(self, at: Fraction, amount: Fraction) -> Fraction:
        """Return the earliest time at which a denied ``amount`` would fit."""
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Bucket of ``capacity`` tokens refilled at ``rate`` tokens per second."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        super().__init__(self.capacity)
        self._rate = _exact(self.rate)
        self._capacity = _exact(self.capacity)
        self._tokens = self._capacity
        self._updated: Fraction | None = None

    def _advance(self, at: Fraction) -> None:
        if self._updated is not None:
            refill = (at - self._updated) * self._rate
            self._tokens = min(self._capacity, self._tokens + refill)
        self._updated = at

    def _available(self, at: Fraction) -> Fraction:
        return self._tokens

    def _consume(self, amount: Fraction) -> None:
        self._tokens -= amount

    def _ready_at(self, at: Fraction, amount: Fraction) -> Fraction:
        return at + (amount - self._tokens) / self._rate


class SlidingWindowCounter(_Limiter):
    """Approximate limit of ``limit`` units per sliding ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive(limit, "limit")
        self.window_s = _positive(window_s, "window_s")
        super().__init__(self.limit)
        self._limit = _exact(self.limit)
        self._window = _exact(self.window_s)
        self._index: int | None = None
        self._previous = Fraction(0)
        self._current = Fraction(0)

    def _advance(self, at: Fraction) -> None:
        index = at // self._window
        if self._index is not None and index != self._index:
            adjacent = index == self._index + 1
            self._previous = self._current if adjacent else Fraction(0)
            self._current = Fraction(0)
        self._index = index

    def _available(self, at: Fraction) -> Fraction:
        overlap = 1 - (at % self._window) / self._window
        return self._limit - self._current - self._previous * overlap

    def _consume(self, amount: Fraction) -> None:
        self._current += amount

    def _ready_at(self, at: Fraction, amount: Fraction) -> Fraction:
        window_start = at - at % self._window
        budget = self._limit - amount
        if self._current <= budget:
            # Fits this window once enough of the previous one has slid out.
            fading, room = self._previous, budget - self._current
        else:
            # Must wait for this window's own count to slide out during the next.
            window_start += self._window
            fading, room = self._current, budget
        return window_start + self._window * (1 - room / fading)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[Request | float]
) -> SimulationResult:
    """Replay ``trace`` through ``limiter``, continuing from its current state.

    Trace entries are :class:`Request` objects or bare timestamps (cost 1).
    Equal timestamps form a burst and are decided in trace order.  The whole
    trace is validated first: any invalid or out-of-order entry raises
    ``ValueError`` before a single request is decided.
    """
    if not isinstance(limiter, _Limiter):
        raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    if isinstance(trace, (str, bytes)) or not isinstance(trace, Iterable):
        raise ValueError("trace must be an iterable of requests or timestamps")
    requests = [item if isinstance(item, Request) else Request(item) for item in trace]
    previous = limiter._last
    for request in requests:
        limiter._check(request, previous)
        previous = request.timestamp

    decisions = tuple(limiter.acquire(r.timestamp, r.cost) for r in requests)
    total = len(decisions)
    denied = sum(not decision.allowed for decision in decisions)
    stats = RejectionStats(
        total=total,
        allowed=total - denied,
        denied=denied,
        rejection_rate=denied / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)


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


def _exact(value: float) -> Fraction:
    return Fraction(repr(value))


def _round_down(value: Fraction) -> float:
    # Never report more quota than there is, even by a rounding error.
    number = float(value)
    return math.nextafter(number, -math.inf) if _exact(number) > value else number


def _wait(now: float, ready: Fraction) -> float:
    """Return a float delay such that ``now + delay`` is not before ``ready``."""
    try:
        delay = float(ready - _exact(now))
        target = float(ready)
    except OverflowError:
        return math.inf
    retry_at = now + delay
    if math.isinf(retry_at) or _exact(retry_at) >= ready:
        return delay
    # The sum rounded to just before ``ready``: aim for the next float instead.
    if _exact(target) < ready:
        target = math.nextafter(target, math.inf)
    delay = target - now
    while now + delay < target:
        delay = math.nextafter(delay, math.inf)
    return delay
