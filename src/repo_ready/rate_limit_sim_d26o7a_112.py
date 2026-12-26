"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

All time is supplied explicitly as finite float timestamps in seconds; no
wall-clock calls are made and only the standard library is used.

Arithmetic is exact: every float timestamp/rate/capacity is interpreted by its
shortest round-trip decimal representation (``repr``) and converted to a
``Fraction``.  This makes decimal-looking inputs behave as written (ten refills
of 0.1 at rate 1.0 yield exactly one token) and makes ``retry_after_s`` honest:
the value returned is guaranteed to admit a request when the caller comes back
at ``now + retry_after_s`` (computed in float arithmetic, as a caller would).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, List, Sequence, Tuple, Union

__all__ = [
    "Decision",
    "SlidingWindowCounter",
    "TokenBucket",
    "TraceStats",
    "simulate",
]

Number = Union[int, float]

_MAX_RETRY_NUDGES = 64


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is 0.0 for allowed requests and the time (seconds from the
    request timestamp) after which a retry is admitted for denied requests.
    ``remaining`` is the quota left after the decision (tokens for the bucket,
    weighted admissions headroom for the sliding window).
    """

    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class TraceStats:
    """Aggregate rejection statistics for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


def _finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    try:
        result = float(value)
    except OverflowError as exc:  # pragma: no cover - huge ints only
        raise ValueError(f"{name} is out of float range") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(name: str, value: object) -> float:
    result = _finite_float(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _timestamp(value: object) -> float:
    return _finite_float("timestamp", value)


def _exact(value: float) -> Fraction:
    """Exact rational for the shortest decimal representation of ``value``."""
    return Fraction(repr(float(value)))


def _next_up(candidate: float, now: float) -> float:
    """Nudge a retry offset up by one ulp of the resulting absolute time."""
    return candidate + math.ulp(now + candidate)


class TokenBucket:
    """Token bucket refilled continuously at ``rate_per_s`` up to ``capacity``.

    The bucket starts full at ``start_s``.  Each allowed request consumes one
    token.  Timestamps must be non-decreasing; violations raise ValueError.
    """

    def __init__(self, rate_per_s: Number, capacity: Number, start_s: Number = 0.0) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _finite_float("capacity", capacity)
        if self.capacity < 1.0:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        start = _timestamp(start_s)
        self._rate_q = _exact(self.rate_per_s)
        self._cap_q = _exact(self.capacity)
        self._last_float = start
        self._last_q = _exact(start)
        self._tokens_q = self._cap_q

    @property
    def last_timestamp(self) -> Union[float, None]:
        return self._last_float

    def _tokens_at(self, t_q: Fraction) -> Fraction:
        refilled = self._tokens_q + (t_q - self._last_q) * self._rate_q
        return min(self._cap_q, refilled)

    def _admits_at(self, t: float) -> bool:
        return self._tokens_at(_exact(t)) >= 1

    def request(self, timestamp: Number) -> Decision:
        """Process one request at ``timestamp`` and return its decision."""
        t = _timestamp(timestamp)
        if t < self._last_float:
            raise ValueError(
                f"timestamps must be non-decreasing: {t!r} < {self._last_float!r}"
            )
        t_q = _exact(t)
        tokens = self._tokens_at(t_q)
        if tokens >= 1:
            allowed = True
            retry_after = 0.0
            tokens -= 1
        else:
            allowed = False
            retry_after = self._retry_after(t, tokens)
        self._tokens_q = tokens
        self._last_q = t_q
        self._last_float = t
        return Decision(allowed, retry_after, float(tokens))

    def _retry_after(self, now: float, tokens: Fraction) -> float:
        wait = float((1 - tokens) / self._rate_q)
        if wait <= 0.0:  # pragma: no cover - guarded by denial branch
            wait = math.ulp(now)
        for _ in range(_MAX_RETRY_NUDGES):
            if self._admits_at(now + wait):
                return wait
            wait = _next_up(wait, now)
        raise RuntimeError("could not compute an admitting retry_after_s")  # pragma: no cover


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds.

    The estimated load at time ``t`` is ``previous * (1 - elapsed) + current``
    where ``elapsed`` is the fraction of the current window already gone.  A
    request is admitted while ``estimate + 1 <= limit``.  Windows are anchored
    at time 0.
    """

    def __init__(self, limit: int, window_s: Number) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be positive, got {limit!r}")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self._window_q = _exact(self.window_s)
        self._index: Union[int, None] = None
        self._prev = 0
        self._cur = 0
        self._last_float: Union[float, None] = None

    @property
    def last_timestamp(self) -> Union[float, None]:
        return self._last_float

    def _view(self, t_q: Fraction) -> Tuple[int, int, int]:
        """Window index, previous count and current count as seen at ``t_q``."""
        window = math.floor(t_q / self._window_q)
        if self._index is None:
            return window, 0, 0
        if window == self._index:
            return window, self._prev, self._cur
        if window == self._index + 1:
            return window, self._cur, 0
        return window, 0, 0

    def _estimate(self, t_q: Fraction, view: Tuple[int, int, int]) -> Fraction:
        window, prev, cur = view
        elapsed = (t_q - window * self._window_q) / self._window_q
        return prev * (1 - elapsed) + cur

    def _admits_at(self, t: float) -> bool:
        t_q = _exact(t)
        view = self._view(t_q)
        return self._estimate(t_q, view) + 1 <= self.limit

    def _retry_after(self, now: float, view: Tuple[int, int, int]) -> float:
        now_q = _exact(now)
        window, prev, cur = view
        if cur + 1 > self.limit:
            # Current window is saturated; at the next boundary it becomes the
            # previous window (prev = cur) with an empty current window.
            window, prev, cur = window + 1, cur, 0
        # Denied with cur + 1 <= limit implies prev > 0.  The estimate falls
        # linearly through the window until it reaches limit - 1.
        frac = 1 - Fraction(self.limit - 1 - cur, prev)
        target = (window + frac) * self._window_q
        wait = float(target - now_q)
        if wait <= 0.0:
            wait = math.ulp(now)
        for _ in range(_MAX_RETRY_NUDGES):
            if self._admits_at(now + wait):
                return wait
            wait = _next_up(wait, now)
        raise RuntimeError("could not compute an admitting retry_after_s")  # pragma: no cover

    def request(self, timestamp: Number) -> Decision:
        """Process one request at ``timestamp`` and return its decision."""
        t = _timestamp(timestamp)
        if self._last_float is not None and t < self._last_float:
            raise ValueError(
                f"timestamps must be non-decreasing: {t!r} < {self._last_float!r}"
            )
        t_q = _exact(t)
        view = self._view(t_q)
        window, prev, cur = view
        estimate = self._estimate(t_q, view)
        if estimate + 1 <= self.limit:
            allowed = True
            retry_after = 0.0
            cur += 1
            estimate += 1
        else:
            allowed = False
            retry_after = self._retry_after(t, view)
        self._index = window
        self._prev = prev
        self._cur = cur
        self._last_float = t
        return Decision(allowed, retry_after, float(self.limit - estimate))


def simulate(
    limiter: Union[TokenBucket, SlidingWindowCounter],
    timestamps: Iterable[Number],
) -> Tuple[List[Decision], TraceStats]:
    """Replay a bursty trace of request timestamps through ``limiter``.

    The whole trace is validated (finite, non-decreasing) before any request is
    applied, so an invalid trace leaves the limiter untouched.
    """
    stamps: Sequence[float] = [_timestamp(t) for t in timestamps]
    prior = limiter.last_timestamp
    for current in stamps:
        if prior is not None and current < prior:
            raise ValueError(
                f"trace timestamps must be non-decreasing: {current!r} < {prior!r}"
            )
        prior = current
    decisions = [limiter.request(t) for t in stamps]
    denied = [d for d in decisions if not d.allowed]
    total = len(decisions)
    stats = TraceStats(
        total=total,
        allowed=total - len(denied),
        denied=len(denied),
        rejection_rate=(len(denied) / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in denied), default=0.0),
    )
    return decisions, stats
