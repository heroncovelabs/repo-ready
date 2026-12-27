"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Both limiters are driven by explicit float timestamps (seconds); they never read
the wall clock and use only the standard library.

Precision: all internal arithmetic is exact rational arithmetic (``Fraction``).
Each float input is converted through its shortest round-trip decimal form
(``repr``), so ``0.1`` is exactly one tenth and ten refills of ``0.1`` tokens
give exactly one whole token. ``retry_after_s`` is the smallest float delay (found
by a short search) such that a caller who retries at ``now + retry_after_s``
(in float arithmetic) is admitted. A denied request therefore never reports
``0.0``.

Invalid parameters and non-monotonic or non-finite timestamps raise
``ValueError`` (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

_MAX_RETRY_NUDGES = 64


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``time_s``.

    ``remaining`` is the quota left after this request: tokens for a token bucket,
    ``limit - estimated_count`` for a sliding-window counter.
    """

    time_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite_float(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _exact(value: float) -> Fraction:
    """Exact rational of a float's shortest decimal representation."""
    return Fraction(repr(float(value)))


def _timestamp(value: object, name: str = "timestamp") -> float:
    return _finite_float(value, name)


def _retry_after(
    now_s: float, earliest: Fraction, admits: Callable[[float], bool]
) -> float:
    """Smallest float delay ``r`` with ``admits(now_s + r)`` near ``earliest``.

    Starts from the exact earliest admission time rounded to a float and nudges
    it upward by one ulp at a time until the caller's float arithmetic
    ``now_s + r`` is admitted. ``r`` is never 0.0 for a denied request.
    """
    try:
        target = float(earliest)
    except OverflowError as exc:
        raise ValueError("retry_after_s is not representable") from exc
    if not math.isfinite(target):
        raise ValueError("retry_after_s is not representable")
    for _ in range(_MAX_RETRY_NUDGES):
        retry = target - now_s
        if retry > 0 and admits(now_s + retry):
            return retry
        target = math.nextafter(target, math.inf)
    raise RuntimeError("could not resolve retry_after_s")


class TokenBucket:
    """Token bucket: ``rate_per_s`` tokens refill per second up to ``capacity``.

    Each request costs one token. The bucket starts full at ``start_s``. Burst
    absorption is up to ``capacity`` back-to-back requests.
    """

    def __init__(self, rate_per_s: float, capacity: float, start_s: float = 0.0) -> None:
        self._rate = _exact(_positive(rate_per_s, "rate_per_s"))
        cap = _positive(capacity, "capacity")
        if cap < 1:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        self._capacity = _exact(cap)
        start = _timestamp(start_s, "start_s")
        self._last = _exact(start)
        self._last_s = start
        self._tokens = self._capacity

    def _refilled(self, now_q: Fraction, tokens: Fraction, last_q: Fraction) -> Fraction:
        return min(self._capacity, tokens + self._rate * (now_q - last_q))

    def _would_admit(self, time_s: float) -> bool:
        now_q = _exact(time_s)
        return self._refilled(now_q, self._tokens, self._last) >= 1

    def allow(self, now_s: float) -> Decision:
        now = _timestamp(now_s, "now_s")
        now_q = _exact(now)
        if now < self._last_s:
            raise ValueError(
                f"timestamps must be monotonic: {now!r} < previous {self._last_s!r}"
            )
        tokens = self._refilled(now_q, self._tokens, self._last)
        if tokens >= 1:
            tokens -= 1
            allowed = True
            retry = 0.0
        else:
            allowed = False
            earliest = now_q + (1 - tokens) / self._rate
            retry = _retry_after(now, earliest, self._would_admit)
        self._tokens = tokens
        self._last = now_q
        self._last_s = now
        return Decision(now, allowed, retry, float(tokens))


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows of ``window_s`` seconds.

    At time ``t`` the estimated count is
    ``previous_count * (share of previous window still overlapping) + current_count``.
    A request is admitted if the estimate plus one stays within ``limit``.
    """

    def __init__(self, limit: int, window_s: float, start_s: float = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be positive, got {limit!r}")
        self._limit = limit
        self._window = _exact(_positive(window_s, "window_s"))
        start = _timestamp(start_s, "start_s")
        self._last_s = start
        self._index = 0
        self._prev = 0
        self._cur = 0
        # Advance to the window containing start.
        self._index, self._prev, self._cur = self._state_at(_exact(start))

    def _state_at(self, now_q: Fraction) -> tuple[int, int, int]:
        """(window index, previous count, current count) at ``now_q`` without mutation."""
        k = math.floor(now_q / self._window)
        if k == self._index:
            return k, self._prev, self._cur
        if k == self._index + 1:
            return k, self._cur, 0
        return k, 0, 0

    def _estimate(self, now_q: Fraction, k: int, prev: int, cur: int) -> Fraction:
        share = 1 - (now_q - k * self._window) / self._window
        return prev * share + cur

    def _would_admit(self, time_s: float) -> bool:
        now_q = _exact(time_s)
        k, prev, cur = self._state_at(now_q)
        return self._estimate(now_q, k, prev, cur) + 1 <= self._limit

    def _earliest(self, now_q: Fraction, k: int, prev: int, cur: int) -> Fraction:
        """Earliest exact time >= now_q at which one more request fits.

        Assumes no further admissions. Checks the current window and the next
        two windows, after which the previous count has fully expired.
        """
        for index in (k, k + 1, k + 2):
            if index == k:
                p, c = prev, cur
            elif index == k + 1:
                p, c = cur, 0
            else:
                p, c = 0, 0
            if c + 1 > self._limit:
                continue
            if p == 0:
                return max(now_q, index * self._window)
            # Need p * (1 - e) + c + 1 <= limit  =>  e >= 1 - (limit - c - 1) / p
            e = 1 - Fraction(self._limit - c - 1, p)
            if e < 0:
                e = Fraction(0)
            if e >= 1:
                continue
            return max(now_q, (index + e) * self._window)
        raise RuntimeError("no admission time found")  # pragma: no cover

    def allow(self, now_s: float) -> Decision:
        now = _timestamp(now_s, "now_s")
        now_q = _exact(now)
        if now < self._last_s:
            raise ValueError(
                f"timestamps must be monotonic: {now!r} < previous {self._last_s!r}"
            )
        k, prev, cur = self._state_at(now_q)
        estimate = self._estimate(now_q, k, prev, cur)
        if estimate + 1 <= self._limit:
            cur += 1
            estimate += 1
            allowed = True
            retry = 0.0
        else:
            allowed = False
            earliest = self._earliest(now_q, k, prev, cur)
            retry = _retry_after(now, earliest, self._would_admit)
        self._index, self._prev, self._cur = k, prev, cur
        self._last_s = now
        return Decision(now, allowed, retry, float(self._limit - estimate))


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationResult:
    """Run a request trace through ``limiter`` and aggregate rejection stats.

    The whole trace is validated before any request is processed: every
    timestamp must be finite and non-decreasing, and not earlier than the
    limiter's last processed time.
    """
    times = [_timestamp(t) for t in timestamps]
    previous = limiter._last_s  # noqa: SLF001 - shared module-internal state
    for t in times:
        if t < previous:
            raise ValueError(
                f"trace timestamps must be monotonic: {t!r} < previous {previous!r}"
            )
        previous = t
    decisions = tuple(limiter.allow(t) for t in times)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    return SimulationResult(
        decisions=decisions,
        stats=RejectionStats(
            total=total, allowed=allowed, rejected=rejected, rejection_rate=rate
        ),
    )
