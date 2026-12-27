"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Both limiters are driven by explicit float timestamps (seconds); they never
read a wall clock.  Internally all arithmetic is exact (``fractions.Fraction``)
over the shortest decimal representation of each float (``repr``), so for
example ten refills of ``0.1`` yield exactly one token, and a request retried
after exactly ``retry_after_s`` is admitted, even at rates such as ``0.3`` or
``1.1`` and at large timestamps.

``retry_after_s`` is the smallest float (up to float rounding of the caller's
``now + retry_after_s`` sum) at which the caller's retry is admitted; a denied
request never reports ``0.0``.

Invalid parameters and non-monotonic or non-finite timestamps raise
``ValueError`` (fail-closed).  Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence, Union

__all__ = [
    "Decision",
    "RateLimiter",
    "SlidingWindowCounter",
    "TokenBucket",
    "TraceResult",
    "TraceStats",
    "simulate",
]

Number = Union[int, float]


def _check_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


def _positive(name: str, value: object) -> float:
    f = _check_real(name, value)
    if f <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return f


def _exact(x: float) -> Fraction:
    """Exact value of a float's shortest decimal representation."""
    return Fraction(repr(float(x)))


def _ceil_float_at_least(target: Fraction, now: float, admissible) -> float:
    """Return the smallest float ``f`` (approximately) such that
    ``admissible(exact(now + f))`` holds, starting from the exact ``target``
    offset ``target - exact(now)``."""
    f = float(target - _exact(now))
    if f <= 0.0:
        f = math.ulp(0.0)
    t2 = now + f
    while not admissible(_exact(t2)):
        t2 = math.nextafter(t2, math.inf)
    retry = t2 - now
    while not admissible(_exact(now + retry)):  # pragma: no cover - guard
        retry = math.nextafter(retry, math.inf)
    return retry


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request at timestamp ``t``."""

    t: float
    allowed: bool
    retry_after_s: float
    remaining: float


class RateLimiter:
    """Common interface: ``try_request(now)`` returns a :class:`Decision`."""

    def try_request(self, now: Number) -> Decision:  # pragma: no cover - abstract
        raise NotImplementedError

    def _check_time(self, now: object) -> tuple[float, Fraction]:
        t = _check_real("timestamp", now)
        if self._last_t is not None and t < self._last_t:
            raise ValueError(
                f"timestamps must be monotonic: {t!r} < {self._last_t!r}"
            )
        return t, _exact(t)


class TokenBucket(RateLimiter):
    """Token bucket refilling at ``rate_per_s`` tokens/second up to ``capacity``.

    The bucket starts full at ``start_s``.  Each allowed request consumes one
    token.
    """

    def __init__(self, rate_per_s: Number, capacity: Number, start_s: Number = 0.0) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._rate = _exact(self.rate_per_s)
        self._cap = _exact(self.capacity)
        start = _check_real("start_s", start_s)
        self._last_t: float | None = start
        self._last = _exact(start)
        self._tokens: Fraction = self._cap

    def _tokens_at(self, t: Fraction) -> Fraction:
        return min(self._cap, self._tokens + self._rate * (t - self._last))

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed request."""
        return float(self._tokens)

    def try_request(self, now: Number) -> Decision:
        t, te = self._check_time(now)
        available = self._tokens_at(te)
        if available >= 1:
            self._tokens = available - 1
            self._last, self._last_t = te, t
            return Decision(t, True, 0.0, float(self._tokens))
        self._tokens, self._last, self._last_t = available, te, t
        wait_exact = (1 - available) / self._rate
        base = self._last

        def admissible(x: Fraction) -> bool:
            return self._tokens_at(x) >= 1

        retry = _ceil_float_at_least(base + wait_exact, t, admissible)
        return Decision(t, False, retry, float(available))


class SlidingWindowCounter(RateLimiter):
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Fixed windows of length ``window_s`` aligned at multiples of ``window_s``.
    The estimate at time ``t`` is ``prev * (1 - elapsed/window_s) + cur``,
    where ``prev`` and ``cur`` are the admitted counts of the previous and the
    current window.  A request is admitted while the estimate plus one stays
    at most ``limit``.
    """

    def __init__(self, limit: int, window_s: Number, start_s: Number = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit!r}")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self._w = _exact(self.window_s)
        start = _check_real("start_s", start_s)
        self._last_t: float | None = start
        self._win = self._index(_exact(start))
        self._cur = 0
        self._prev = 0

    def _index(self, t: Fraction) -> int:
        return math.floor(t / self._w)

    def _effective(self, j: int) -> tuple[int, int]:
        """(prev, cur) counts seen from window ``j`` (j >= stored window)."""
        if j == self._win:
            return self._prev, self._cur
        if j == self._win + 1:
            return self._cur, 0
        return 0, 0

    def _estimate(self, t: Fraction) -> Fraction:
        j = self._index(t)
        prev, cur = self._effective(j)
        frac = t / self._w - j  # position inside window j, in [0, 1)
        return prev * (1 - frac) + cur

    @property
    def remaining(self) -> float:
        """Requests still admissible (fractional estimate) as of last request."""
        return max(0.0, float(self.limit - self._estimate(self._last_exact())))

    def _last_exact(self) -> Fraction:
        return _exact(self._last_t) if self._last_t is not None else Fraction(0)

    def _earliest_admit(self, t: Fraction) -> Fraction:
        """Earliest exact time >= t at which a request is admitted."""
        k = self._index(t)
        for j in (k, k + 1, k + 2):
            prev, cur = self._effective(j)
            need = self.limit - 1 - cur
            if need < 0:
                continue
            start = j * self._w
            if prev <= need:
                cand = start
            else:
                cand = start + self._w * (1 - Fraction(need, prev))
            if cand < start + self._w:
                return max(t, cand)
        raise AssertionError("unreachable")  # pragma: no cover

    def try_request(self, now: Number) -> Decision:
        t, te = self._check_time(now)
        j = self._index(te)
        if j > self._win:
            if j == self._win + 1:
                self._prev, self._cur = self._cur, 0
            else:
                self._prev, self._cur = 0, 0
            self._win = j
        self._last_t = t
        if self._estimate(te) + 1 <= self.limit:
            self._cur += 1
            return Decision(t, True, 0.0, float(self.limit - self._estimate(te)))

        earliest = self._earliest_admit(te)

        def admissible(x: Fraction) -> bool:
            return self._estimate(x) + 1 <= self.limit

        retry = _ceil_float_at_least(earliest, t, admissible)
        remaining = max(0.0, float(self.limit - self._estimate(te)))
        return Decision(t, False, retry, remaining)


@dataclass(frozen=True)
class TraceStats:
    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class TraceResult:
    decisions: tuple[Decision, ...]
    stats: TraceStats


def simulate(limiter: RateLimiter, timestamps: Iterable[Number]) -> TraceResult:
    """Replay a request trace through ``limiter``.

    The whole trace is validated (finite, non-decreasing timestamps) before any
    request is processed, so an invalid trace leaves the limiter untouched.
    """
    ts: Sequence[float] = [_check_real("timestamp", t) for t in timestamps]
    prev_t: float | None = None
    for t in ts:
        if prev_t is not None and t < prev_t:
            raise ValueError(f"trace timestamps must be monotonic: {t!r} < {prev_t!r}")
        prev_t = t
    decisions = tuple(limiter.try_request(t) for t in ts)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return TraceResult(decisions, TraceStats(total, allowed, denied, rate))
