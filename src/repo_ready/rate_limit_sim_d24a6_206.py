"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven only by the timestamps passed to ``allow``; the wall
clock is never read, so the same trace always gives the same decisions.

* :class:`TokenBucket` holds up to ``capacity`` tokens, starts full and refills
  continuously at ``refill_rate`` tokens per second.
* :class:`SlidingWindowCounter` keeps one counter per fixed window (aligned to
  timestamp 0) and estimates usage as the current count plus the previous
  count weighted by how much of that window the sliding window still covers.

:func:`simulate` replays a request trace and returns a :class:`SimulationResult`
with one :class:`Decision` per request and aggregate :class:`RejectionStats`.

Floats are read as the decimal they print as and state is kept as exact
fractions, so refills do not accumulate rounding error.  Invalid parameters and
traces raise ``ValueError`` without changing any limiter state.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Request:
    """One request in a trace; ``cost`` is the quota it consumes."""

    timestamp: float
    cost: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _finite(self.timestamp, "timestamp"))
        object.__setattr__(self, "cost", _positive(self.cost, "cost"))


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after the decision.  ``retry_after_s`` is
    0.0 when allowed.  When denied, the same request succeeds at
    ``timestamp + retry_after_s`` if nothing else is admitted meanwhile; it is
    ``None`` if no finite wait helps (the cost exceeds the whole quota).
    """

    timestamp: float
    cost: float
    allowed: bool
    remaining: float
    retry_after_s: float | None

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
    """Aggregate counts for a trace.

    ``rejection_rate`` is 0.0 for an empty trace.  ``max_retry_after_s``
    ignores requests that can never succeed.
    """

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "total": self.total,
            "allowed": self.allowed,
            "rejected": self.rejected,
            "rejection_rate": self.rejection_rate,
            "max_retry_after_s": self.max_retry_after_s,
        }


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions, in trace order, and their aggregate stats."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats

    def to_dict(self) -> dict[str, object]:
        return {
            "decisions": [decision.to_dict() for decision in self.decisions],
            "stats": self.stats.to_dict(),
        }


class TokenBucket:
    """Token bucket of ``capacity`` tokens refilled at ``refill_rate`` per second."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self._capacity = _exact(_positive(capacity, "capacity"))
        self._refill_rate = _exact(_positive(refill_rate, "refill_rate"))
        self.reset()

    def reset(self) -> None:
        """Return to a full bucket that has seen no requests."""
        self._tokens = self._capacity
        self._last: float | None = None

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request; ``timestamp`` must not precede the previous one."""
        request = Request(timestamp, cost)
        _check_order(self._last, request.timestamp)
        now, need = _exact(request.timestamp), _exact(request.cost)
        if self._last is not None:
            refill = (now - _exact(self._last)) * self._refill_rate
            self._tokens = min(self._capacity, self._tokens + refill)
        self._last = request.timestamp

        allowed = need <= self._tokens
        retry_after: float | None = 0.0
        if allowed:
            self._tokens -= need
        elif need > self._capacity:
            retry_after = None
        else:
            ready_at = now + (need - self._tokens) / self._refill_rate
            retry_after = _wait_until(request.timestamp, ready_at)
        return Decision(
            request.timestamp, request.cost, allowed, float(self._tokens), retry_after
        )


class SlidingWindowCounter:
    """Allow an estimated ``limit`` of cost per sliding ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self._limit = _exact(_positive(limit, "limit"))
        self._window = _exact(_positive(window_s, "window_s"))
        self.reset()

    def reset(self) -> None:
        """Return to empty windows that have seen no requests."""
        self._index = 0
        self._previous = Fraction(0)
        self._current = Fraction(0)
        self._last: float | None = None

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request; ``timestamp`` must not precede the previous one."""
        request = Request(timestamp, cost)
        _check_order(self._last, request.timestamp)
        now, need = _exact(request.timestamp), _exact(request.cost)
        self._roll_to(math.floor(now / self._window))
        self._last = request.timestamp

        weight = self._index + 1 - now / self._window
        used = self._previous * weight + self._current
        allowed = used + need <= self._limit
        retry_after: float | None = 0.0
        if allowed:
            self._current += need
            used += need
        elif need > self._limit:
            retry_after = None
        else:
            retry_after = _wait_until(request.timestamp, self._ready_at(need))
        # Usage never exceeds the limit: it only grows through admissions.
        return Decision(
            request.timestamp, request.cost, allowed, float(self._limit - used), retry_after
        )

    def _roll_to(self, index: int) -> None:
        if index != self._index:
            adjacent = index == self._index + 1
            self._previous = self._current if adjacent else Fraction(0)
            self._current = Fraction(0)
            self._index = index

    def _ready_at(self, need: Fraction) -> Fraction:
        """Return when a currently denied request of cost ``need`` would fit."""
        index, decaying = self._index, self._previous
        headroom = self._limit - need - self._current
        if headroom < 0:
            # The current count alone blocks the request, so it has to become
            # the previous window and decay there.
            index, decaying = index + 1, self._current
            headroom = self._limit - need
        return (index + 1 - headroom / decaying) * self._window


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[Request | float]
) -> SimulationResult:
    """Replay ``trace`` (requests, or bare timestamps of cost 1) on ``limiter``.

    The limiter is reset first, so repeated runs give identical results.  The
    whole trace is validated before that: a malformed entry or a decreasing
    timestamp raises ``ValueError`` and leaves the limiter untouched.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    requests = _validated_trace(trace)
    limiter.reset()
    decisions = tuple(limiter.allow(r.timestamp, r.cost) for r in requests)

    total = len(decisions)
    rejected = sum(not d.allowed for d in decisions)
    stats = RejectionStats(
        total=total,
        allowed=total - rejected,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max(
            (d.retry_after_s for d in decisions if d.retry_after_s is not None), default=0.0
        ),
    )
    return SimulationResult(decisions, stats)


def _validated_trace(trace: Iterable[Request | float]) -> list[Request]:
    if isinstance(trace, (str, bytes)) or not isinstance(trace, Iterable):
        raise ValueError("trace must be an iterable of requests or timestamps")
    requests: list[Request] = []
    last: float | None = None
    for item in trace:
        request = item if isinstance(item, Request) else Request(item)
        _check_order(last, request.timestamp)
        last = request.timestamp
        requests.append(request)
    return requests


def _check_order(last: float | None, timestamp: float) -> None:
    if last is not None and timestamp < last:
        raise ValueError(f"timestamps must be non-decreasing: {timestamp!r} follows {last!r}")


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
    # Via repr, so that 0.1 means exactly 1/10.
    return Fraction(repr(value))


def _wait_until(now: float, ready_at: Fraction) -> float | None:
    """Return a float wait for which ``now + wait`` is not before ``ready_at``.

    Returns ``None`` if the wait is too long to represent as a float.
    """
    try:
        wait = float(ready_at - _exact(now))
        target = float(ready_at)
    except OverflowError:
        return None
    if _exact(target) < ready_at:
        target = math.nextafter(target, math.inf)
    if now + wait < target:
        wait = target - now
        if now + wait < target:
            wait = math.nextafter(wait, math.inf)
    return wait if math.isfinite(now + wait) else None
