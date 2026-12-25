"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Nothing here reads the wall clock: every decision is
driven by explicit float timestamps (seconds) supplied by the caller::

    bucket = TokenBucket(rate_per_s=2.0, capacity=5.0)
    result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5])

Two limiters are provided:

``TokenBucket(rate_per_s, capacity, start_s=0.0)``
    Starts full at ``capacity`` tokens (so it absorbs a burst of up to
    ``capacity`` requests) and refills continuously at ``rate_per_s``.  Each
    request costs one token.

``SlidingWindowCounter(limit, window_s)``
    Fixed windows of ``window_s`` seconds aligned to ``0``.  The estimate for
    a request at time ``t`` is ``previous * (1 - elapsed / window_s) +
    current``, where ``previous`` and ``current`` are the admitted counts of
    the previous and current window and ``elapsed`` is the time since the
    current window started.  A request is admitted while ``estimate + 1 <=
    limit``.

Exact timekeeping
-----------------
A float such as ``0.1`` is read as the decimal it prints as (``repr``), not
as its binary approximation, and all refill and window arithmetic uses
:class:`fractions.Fraction`.  Ten refills of ``0.1`` tokens therefore add up
to exactly one token, and a value that was exactly reachable stays reachable.

Retry-after
-----------
A denied request gets ``retry_after_s``: the smallest float delay found, by
stepping one float ulp at a time, for which a request at ``now + retry_after_s``
(computed in float arithmetic, as a client would) is admitted.  It is always
strictly positive for a denied request.

Validation
----------
Every invalid parameter or trace (non-numeric, boolean, non-finite, non-positive
rate/window, capacity or limit below one token, decreasing timestamps) raises
:class:`ValueError`.  Nothing is silently clamped.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterable, Optional, Tuple

__all__ = [
    "Decision",
    "SimulationResult",
    "SimulationStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Upper bound on ulp steps taken while searching for a retry-after value.
# The search normally needs only a handful; this guards against a non-terminating loop.
_MAX_NUDGE_STEPS = 10_000


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(name: str, value: object, minimum: float = 0.0) -> float:
    result = _finite(name, value)
    if result <= minimum:
        raise ValueError(f"{name} must be greater than {minimum:g}, got {value!r}")
    return result


def _exact(value: float) -> Fraction:
    """Read a float as the decimal it prints as, so arithmetic on it is exact."""
    return Fraction(repr(float(value)))


def _retry_after_s(now: float, target: Fraction, admits: Callable[[float], bool]) -> float:
    """Smallest float delay ``d > 0`` (searched upward from ``target``) that is admitted.

    ``admits(t)`` must answer whether a request at float time ``t`` would be
    admitted from the current, non-mutated limiter state.  The delay is
    checked as ``now + d`` in float arithmetic, exactly as a client computes it.
    """
    candidate = float(target)
    for _ in range(_MAX_NUDGE_STEPS):
        delay = candidate - now
        if delay > 0.0 and admits(now + delay):
            return delay
        candidate = math.nextafter(candidate, math.inf)
    raise RuntimeError("could not find a retry-after value within the search bound")


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for an allowed request and strictly positive
    for a denied one.  ``remaining`` is the quota left after the decision
    (tokens for a bucket, ``limit - estimate`` for a sliding window).
    """

    time_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: Tuple[Decision, ...]
    stats: SimulationStats


class _Limiter:
    """Common timestamp validation for the limiters."""

    _last_s: Optional[float]

    def _check_time(self, time_s: object) -> float:
        now = _finite("time_s", time_s)
        if self._last_s is not None and now < self._last_s:
            raise ValueError(
                f"timestamps must be monotonic: {now!r} is before {self._last_s!r}"
            )
        return now

    def try_acquire(self, time_s: float) -> Decision:  # pragma: no cover - abstract
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket that starts full and refills at ``rate_per_s`` tokens per second."""

    def __init__(self, rate_per_s: float, capacity: float, start_s: float = 0.0) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity, minimum=0.0)
        if self.capacity < 1.0:
            raise ValueError(f"capacity must hold at least one token, got {capacity!r}")
        self._rate = _exact(self.rate_per_s)
        self._cap = _exact(self.capacity)
        start = _finite("start_s", start_s)
        self._last_s = start
        self._last_exact = _exact(start)
        self._tokens = self._cap

    def _tokens_at(self, time_s: float) -> Fraction:
        refilled = self._tokens + (_exact(time_s) - self._last_exact) * self._rate
        return min(self._cap, refilled)

    def try_acquire(self, time_s: float) -> Decision:
        now = self._check_time(time_s)
        tokens = self._tokens_at(now)
        if tokens >= 1:
            tokens -= 1
            allowed = True
            retry_after = 0.0
        else:
            allowed = False
            target = _exact(now) + (1 - tokens) / self._rate
            retry_after = _retry_after_s(
                now, target, lambda t: self._tokens_at(t) >= 1
            )
        self._tokens = tokens
        self._last_s = now
        self._last_exact = _exact(now)
        return Decision(now, allowed, retry_after, float(tokens))


class SlidingWindowCounter(_Limiter):
    """Two fixed windows of ``window_s`` seconds with a weighted estimate."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        if self.limit < 1.0:
            raise ValueError(f"limit must allow at least one request, got {limit!r}")
        self.window_s = _positive("window_s", window_s)
        self._limit = _exact(self.limit)
        self._window = _exact(self.window_s)
        self._last_s = None
        self._index = 0
        self._prev = 0
        self._cur = 0

    def _view(self, time_s: float) -> Tuple[int, int, int, Fraction]:
        """Return ``(window_index, previous, current, offset)`` at ``time_s``.

        ``offset`` is the elapsed fraction of the window, in ``[0, 1)``.
        """
        position = _exact(time_s) / self._window
        index = math.floor(position)
        offset = position - index
        if index == self._index:
            return index, self._prev, self._cur, offset
        if index == self._index + 1:
            return index, self._cur, 0, offset
        return index, 0, 0, offset

    @staticmethod
    def _estimate(prev: int, cur: int, offset: Fraction) -> Fraction:
        return prev * (1 - offset) + cur

    def _admits(self, time_s: float) -> bool:
        _, prev, cur, offset = self._view(time_s)
        return self._estimate(prev, cur, offset) + 1 <= self._limit

    def _retry_target(self, index: int, prev: int, cur: int, offset: Fraction) -> Fraction:
        """Exact time at which the next request is admitted, given a denial now."""
        limit = self._limit
        # Within the current window the previous weight shrinks as time passes.
        if cur + 1 <= limit and prev > 0:
            needed = 1 - (limit - 1 - cur) / prev
            if needed < 1:
                return (index + max(needed, Fraction(0))) * self._window
        # Otherwise the next window carries the current count as its previous count.
        carried = Fraction(0)
        if cur > limit - 1:
            carried = 1 - (limit - 1) / cur
        return (index + 1 + carried) * self._window

    def try_acquire(self, time_s: float) -> Decision:
        now = self._check_time(time_s)
        index, prev, cur, offset = self._view(now)
        estimate = self._estimate(prev, cur, offset)
        if estimate + 1 <= self._limit:
            cur += 1
            allowed = True
            retry_after = 0.0
        else:
            allowed = False
            target = self._retry_target(index, prev, cur, offset)
            retry_after = _retry_after_s(now, target, self._admits)
        remaining = float(self._limit - (estimate + (1 if allowed else 0)))
        self._index, self._prev, self._cur = index, prev, cur
        self._last_s = now
        return Decision(now, allowed, retry_after, remaining)


def simulate(limiter: _Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Run each request timestamp through ``limiter`` in order.

    The trace is validated as it is consumed; a non-monotonic or non-finite
    timestamp raises :class:`ValueError` and no partial result is returned.
    """
    decisions = []
    for time_s in timestamps:
        decisions.append(limiter.try_acquire(time_s))
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
    )
    return SimulationResult(tuple(decisions), stats)
