"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (no
wall-clock access) and implemented with the standard library only:

* :class:`TokenBucket` holds up to ``capacity`` tokens, refills at
  ``rate_per_s`` tokens per second and starts full.  Each request costs one
  token.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  seconds using two fixed windows.  The estimate at time ``t`` is the count
  admitted in the previous window times the share of that window that still
  overlaps the trailing ``window_s`` interval, plus the count admitted in the
  current window.  A request is admitted while ``estimate + 1 <= limit``.

Arithmetic precision
--------------------
Timestamps, rates and windows are read through their shortest round-trip
decimal ``repr`` and computed with :class:`fractions.Fraction`, so that
``0.3 - 0.2`` is exactly ``0.1`` and ten refills of ``0.1`` at a rate of 1
token/s produce exactly one whole token.  ``retry_after_s`` is solved exactly
and then rounded to a float that is verified: ``now + retry_after_s`` (in float
arithmetic, as a caller would compute it) is guaranteed to be admitted.

Trace inputs
------------
Timestamps must be finite real numbers and must not decrease.  Invalid
parameters or non-monotonic timestamps raise :class:`ValueError` before any
state is changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterable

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

    ``remaining`` is the tokens left in a :class:`TokenBucket`, or the
    estimated request headroom (``limit - estimate``, never negative) of a
    :class:`SlidingWindowCounter`, measured after this request.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    longest_denial_streak: int


def _real(name: str, value: object, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of float range") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}")
    if positive and number <= 0:
        raise ValueError(f"{name} must be positive, got {number!r}")
    return number


def _exact(value: float) -> Fraction:
    """Exact rational value of the shortest decimal representation of a float."""
    return Fraction(repr(value))


def _wait_until_admitted(
    now: float,
    exact_wait: Fraction,
    admits: Callable[[float], bool],
) -> float:
    """Float wait for which ``admits(now + wait)`` holds, as close to ``exact_wait`` as possible.

    The search moves the absolute target time upward one float at a time, so
    rounding in ``now + wait`` at large timestamps cannot make a caller who
    waits exactly ``retry_after_s`` be denied.
    """
    if exact_wait <= 0:
        raise ValueError("exact_wait must be positive")
    try:
        target = now + float(exact_wait)
    except OverflowError as exc:
        raise ValueError("retry_after_s is out of float range") from exc
    for _ in range(256):
        wait = target - now
        if wait > 0 and now + wait == target and admits(target):
            return wait
        target = math.nextafter(target, math.inf)
    raise RuntimeError("could not resolve retry_after_s for the given timestamp")


class _Limiter:
    """Shared timestamp validation for the limiters."""

    _last_ts: float

    def _check_timestamp(self, timestamp: object) -> float:
        ts = _real("timestamp", timestamp, positive=False)
        if ts < self._last_ts:
            raise ValueError(
                f"timestamps must be non-decreasing: {ts!r} < {self._last_ts!r}"
            )
        return ts


class TokenBucket(_Limiter):
    """Token bucket starting full at ``start_time``.

    Parameters
    ----------
    rate_per_s:
        Tokens added per second; must be a positive finite number.
    capacity:
        Maximum tokens held (burst size); must be a positive number >= 1.
    start_time:
        Timestamp at which the bucket is full; first request must not precede it.
    """

    def __init__(
        self, rate_per_s: float, capacity: float, start_time: float = 0.0
    ) -> None:
        self.rate_per_s = _real("rate_per_s", rate_per_s, positive=True)
        self.capacity = _real("capacity", capacity, positive=True)
        if self.capacity < 1:
            raise ValueError("capacity must hold at least one token")
        self._start = _real("start_time", start_time, positive=False)
        self._rate = _exact(self.rate_per_s)
        self._cap = _exact(self.capacity)
        self._tokens = self._cap
        self._last = _exact(self._start)
        self._last_ts = self._start

    def _tokens_at(self, ts: float) -> Fraction:
        elapsed = _exact(ts) - self._last
        return min(self._cap, self._tokens + self._rate * elapsed)

    def try_acquire(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp`` and update the bucket."""
        ts = self._check_timestamp(timestamp)
        tokens = self._tokens_at(ts)
        if tokens >= 1:
            allowed = True
            retry = 0.0
            tokens -= 1
        else:
            allowed = False
            exact_wait = (1 - tokens) / self._rate
            retry = _wait_until_admitted(
                ts, exact_wait, lambda t2: self._tokens_at(t2) >= 1
            )
        self._tokens = tokens
        self._last = _exact(ts)
        self._last_ts = ts
        return Decision(ts, allowed, retry, float(tokens))


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter with two fixed windows of ``window_s`` seconds.

    Windows are aligned to multiples of ``window_s`` (window ``k`` covers
    ``[k * window_s, (k + 1) * window_s)``).

    Parameters
    ----------
    limit:
        Requests allowed per window-length interval; a positive integer.
    window_s:
        Window length in seconds; must be a positive finite number.
    start_time:
        Earliest timestamp accepted; the first request must not precede it.
    """

    def __init__(self, limit: int, window_s: float, start_time: float = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _real("window_s", window_s, positive=True)
        self._w = _exact(self.window_s)
        self._start = _real("start_time", start_time, positive=False)
        self._index = math.floor(_exact(self._start) / self._w)
        self._prev = 0
        self._curr = 0
        self._last_ts = self._start

    def _state_at(self, ts: float) -> tuple[int, int, int, Fraction]:
        """Return ``(index, prev_count, curr_count, offset)`` at ``ts``.

        ``offset`` is the position inside the window with index ``index``,
        in ``[0, 1)``.  Pure: does not modify the limiter.
        """
        pos = _exact(ts) / self._w
        index = math.floor(pos)
        if index == self._index:
            prev, curr = self._prev, self._curr
        elif index == self._index + 1:
            prev, curr = self._curr, 0
        else:
            prev, curr = 0, 0
        return index, prev, curr, pos - index

    def _estimate(self, prev: int, curr: int, offset: Fraction) -> Fraction:
        return prev * (1 - offset) + curr

    def _admits(self, ts: float) -> bool:
        index, prev, curr, offset = self._state_at(ts)
        return self._estimate(prev, curr, offset) + 1 <= self.limit

    def _retry_after(self, ts: float, index: int, prev: int, curr: int, offset: Fraction) -> float:
        """Earliest admission time after a denial, as a wait from ``ts``.

        The estimate only falls as the window slides (no further admissions
        are assumed while the caller waits), so it is solved per window.
        """
        limit = self.limit
        slack = limit - 1 - curr
        # Still inside the current window: prev * (1 - x) must drop to slack.
        if prev > 0 and slack >= 0:
            x = 1 - Fraction(slack) / prev
            if x < 1:
                admit_pos = index + max(x, offset)
                return self._wait(ts, admit_pos)
        # Next window: previous count is the old current count.
        if curr <= limit - 1:
            admit_pos = Fraction(index + 1)
        elif limit - 1 > 0:
            admit_pos = index + 1 + (1 - Fraction(limit - 1) / curr)
        else:
            admit_pos = Fraction(index + 2)
        return self._wait(ts, admit_pos)

    def _wait(self, ts: float, admit_pos: Fraction) -> float:
        exact_wait = admit_pos * self._w - _exact(ts)
        return _wait_until_admitted(ts, exact_wait, self._admits)

    def try_acquire(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp`` and update the counters."""
        ts = self._check_timestamp(timestamp)
        index, prev, curr, offset = self._state_at(ts)
        estimate = self._estimate(prev, curr, offset)
        if estimate + 1 <= self.limit:
            allowed = True
            retry = 0.0
            curr += 1
            estimate += 1
        else:
            allowed = False
            retry = self._retry_after(ts, index, prev, curr, offset)
        self._index, self._prev, self._curr = index, prev, curr
        self._last_ts = ts
        remaining = max(Fraction(0), self.limit - estimate)
        return Decision(ts, allowed, retry, float(remaining))


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
) -> SimulationResult:
    """Run a request trace through ``limiter`` and aggregate rejection stats.

    The whole trace is validated (finite, non-decreasing, not before the
    limiter's last accepted timestamp) before any request is processed, so an
    invalid trace leaves the limiter unchanged.
    """
    stamps = [_real("timestamp", ts, positive=False) for ts in timestamps]
    previous = limiter._last_ts
    for ts in stamps:
        if ts < previous:
            raise ValueError(f"timestamps must be non-decreasing: {ts!r} < {previous!r}")
        previous = ts

    decisions = tuple(limiter.try_acquire(ts) for ts in stamps)
    denied = sum(1 for d in decisions if not d.allowed)
    total = len(decisions)
    longest = current = 0
    for d in decisions:
        current = 0 if d.allowed else current + 1
        longest = max(longest, current)
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=total - denied,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
        longest_denial_streak=longest,
    )
