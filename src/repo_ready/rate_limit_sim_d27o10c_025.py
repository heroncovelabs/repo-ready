"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds);
no wall-clock is ever read and only the Python standard library is used:

:class:`TokenBucket`
    Holds up to ``capacity`` tokens, refilled continuously at ``rate_per_s``.
    It starts full, so an initial burst of up to ``capacity`` requests is
    absorbed.  Each request costs one token.

:class:`SlidingWindowCounter`
    Keeps two fixed windows of ``window_s`` seconds.  The estimate at time
    ``t`` is ``previous * overlap + current`` where ``overlap`` is the share of
    the previous window that still overlaps the sliding window ending at ``t``.
    A request is admitted while ``estimate + 1 <= limit``.

Precision
---------
Timestamps, rates, capacities and windows are converted to exact rationals via
their shortest decimal representation (``repr``), so ``0.1`` is exactly one
tenth and ten refills of ``0.1`` make exactly one token.  Retry-after values
are chosen so that ``now + retry_after_s`` (plain float addition, as a caller
would perform it) is always admitted.  A denied request therefore never gets a
retry-after of ``0.0``.

Traces
------
:func:`simulate` replays a sequence of request timestamps through a limiter and
returns per-request :class:`Decision` records and aggregate
:class:`RejectionStats`.  Invalid parameters and invalid or non-monotonic
timestamps raise :class:`ValueError` (fail-closed).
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

_MAX_ADJUST_STEPS = 256


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the number of tokens (token bucket) or the unused quota
    (sliding window) left after the decision.  ``retry_after_s`` is ``0.0`` for
    admitted requests and the delay after which ``time_s + retry_after_s`` is
    admitted for denied requests.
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
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _exact(value: float) -> Fraction:
    """Exact rational of the shortest decimal representation of a float."""
    return Fraction(repr(float(value)))


def _finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(name: str, value: object) -> float:
    result = _finite_number(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _timestamp(value: object) -> float:
    result = _finite_number("timestamp", value)
    if result < 0.0:
        raise ValueError(f"timestamp must be non-negative, got {value!r}")
    return result


def _retry_after(
    now: float,
    earliest: Fraction,
    admissible: Callable[[Fraction], bool],
) -> float:
    """Smallest-possible retry delay ``r`` with ``admissible(now + r)``.

    ``earliest`` is the exact instant at which the request becomes admissible.
    The returned delay is verified against float addition so that a caller who
    sleeps ``retry_after_s`` and re-submits at ``now + retry_after_s`` is
    admitted.
    """
    t = float(earliest)
    if t <= now:
        t = math.nextafter(now, math.inf)
    for _ in range(_MAX_ADJUST_STEPS):
        if admissible(_exact(t)):
            break
        t = math.nextafter(t, math.inf)
    else:  # pragma: no cover - guarded by the bounded float adjustment
        raise RuntimeError("could not resolve retry-after instant")
    retry = t - now
    # Monotone admissibility: stepping up keeps the instant admissible.
    for _ in range(_MAX_ADJUST_STEPS):
        if now + retry >= t:
            break
        retry = math.nextafter(retry, math.inf)
    return retry


class TokenBucket:
    """Token bucket with continuous refill, driven by explicit timestamps."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if self.capacity < 1.0:
            raise ValueError(
                f"capacity must be at least one token, got {capacity!r}"
            )
        self._rate = _exact(self.rate_per_s)
        self._cap = _exact(self.capacity)
        self._tokens: Fraction = self._cap
        self._last: Fraction | None = None

    def _tokens_at(self, t: Fraction) -> Fraction:
        if self._last is None:
            return self._cap
        return min(self._cap, self._tokens + (t - self._last) * self._rate)

    def acquire(self, now: float) -> Decision:
        """Try to take one token at time ``now`` (seconds, non-decreasing)."""
        t = _timestamp(now)
        exact = _exact(t)
        if self._last is not None and exact < self._last:
            raise ValueError(f"timestamp {now!r} is earlier than the last request")
        tokens = self._tokens_at(exact)
        if tokens >= 1:
            tokens -= 1
            allowed = True
            retry = 0.0
        else:
            allowed = False
            earliest = exact + (1 - tokens) / self._rate
            retry = _retry_after(t, earliest, lambda s: self._tokens_at(s) >= 1)
        self._tokens = tokens
        self._last = exact
        return Decision(time_s=t, allowed=allowed, retry_after_s=retry, remaining=float(tokens))


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be positive, got {limit!r}")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self._window = _exact(self.window_s)
        self._index: int | None = None
        self._prev = 0
        self._cur = 0
        self._last: Fraction | None = None

    def _state(self, k: int) -> tuple[int, int]:
        """(previous, current) admitted counts for window ``k`` (k >= index)."""
        if self._index is None:
            return 0, 0
        if k == self._index:
            return self._prev, self._cur
        if k == self._index + 1:
            return self._cur, 0
        return 0, 0

    def _window_index(self, t: Fraction) -> int:
        return math.floor(t / self._window)

    def _estimate(self, t: Fraction) -> Fraction:
        k = self._window_index(t)
        prev, cur = self._state(k)
        share = (t - k * self._window) / self._window
        return prev * (1 - share) + cur

    def _earliest(self, k0: int, te: Fraction) -> Fraction:
        """Earliest exact instant >= te at which a request is admitted."""
        for k in (k0, k0 + 1, k0 + 2):
            prev, cur = self._state(k)
            if cur + 1 > self.limit:
                continue
            if prev == 0:
                fraction = Fraction(0)
            else:
                fraction = max(Fraction(0), 1 - Fraction(self.limit - cur - 1, 1) / prev)
            if fraction < 1:
                return max(te, k * self._window + fraction * self._window)
        raise RuntimeError("unreachable: a later window always admits")  # pragma: no cover

    def acquire(self, now: float) -> Decision:
        """Try to admit one request at time ``now`` (seconds, non-decreasing)."""
        t = _timestamp(now)
        exact = _exact(t)
        if self._last is not None and exact < self._last:
            raise ValueError(f"timestamp {now!r} is earlier than the last request")
        self._last = exact
        k0 = self._window_index(exact)
        if self._index is None:
            self._index = k0
        elif k0 > self._index:
            self._prev, self._cur = self._state(k0)
            self._index = k0
        est = self._estimate(exact)
        if est + 1 <= self.limit:
            self._cur += 1
            est += 1
            allowed = True
            retry = 0.0
        else:
            allowed = False
            earliest = self._earliest(k0, exact)
            retry = _retry_after(
                t,
                earliest,
                lambda s: self._estimate(s) + 1 <= self.limit,
            )
        return Decision(
            time_s=t,
            allowed=allowed,
            retry_after_s=retry,
            remaining=float(self.limit - est),
        )


def simulate(limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay a request trace through ``limiter`` and aggregate rejections.

    The whole trace is validated before any request is processed: every
    timestamp must be a finite, non-negative number and the sequence must be
    non-decreasing.  The limiter's state advances with the trace.
    """
    times = [_timestamp(t) for t in timestamps]
    for previous, current in zip(times, times[1:]):
        if current < previous:
            raise ValueError(
                f"trace is not monotonic: {current!r} follows {previous!r}"
            )
    decisions = tuple(limiter.acquire(t) for t in times)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    stats = RejectionStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions=decisions, stats=stats)
