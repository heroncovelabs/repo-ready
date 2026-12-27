"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (no
wall-clock access) and implemented with the standard library only:

:class:`TokenBucket`
    Holds up to ``capacity`` tokens, refilled continuously at ``rate`` tokens
    per second, starting full.  A request consumes one token when at least one
    is available.

:class:`SlidingWindowCounter`
    Keeps counts for two fixed windows of ``window_s`` seconds.  The estimate
    is ``previous * overlap + current`` where ``overlap`` is the share of the
    previous window that still overlaps the sliding window.  A request is
    admitted while ``estimate + 1 <= limit``.

Arithmetic
----------
Timestamps, rates and window sizes are converted with ``Fraction(repr(x))``,
so a decimal value such as ``0.1`` is treated as exactly one tenth rather than
its binary approximation.  Ten refills of ``0.1`` at rate ``1.0`` therefore
yield exactly one token.

Retry-after is computed exactly and returned as a float.  A caller that retries
at ``now + retry_after_s`` may lose up to half a unit in the last place of
``now`` to float rounding, so admission checks allow a tolerance of a few ulps
of the current timestamp (expressed in tokens or in window count).  A denied
request therefore always receives a strictly positive ``retry_after_s``.

Traces
------
:func:`simulate_token_bucket` and :func:`simulate_sliding_window` replay a
sequence of timestamps and return per-request :class:`Decision` records plus
aggregate :class:`RejectionStats`.  Invalid parameters, non-finite values and
non-monotonic timestamps raise :class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_sliding_window",
    "simulate_token_bucket",
]

_ULP_TOLERANCE_FACTOR = 8


def _as_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(name: str, value: object) -> Fraction:
    result = _as_float(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return Fraction(repr(result))


def _timestamp(value: object) -> float:
    return _as_float("timestamp", value)


def _exact(value: float) -> Fraction:
    return Fraction(repr(value))


def _tolerance(now: float) -> Fraction:
    """Comparison slack in seconds, a few ulps of the timestamp magnitude."""
    return Fraction(_ULP_TOLERANCE_FACTOR * math.ulp(max(abs(now), 1.0)))


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` when allowed, otherwise the exact wait until
    the request would be admitted.  ``remaining`` is the number of tokens (token
    bucket) or the admissible headroom ``limit - estimate`` (sliding window)
    left after this request was processed.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: RejectionStats


class TokenBucket:
    """Token bucket with continuous refill, driven by explicit timestamps."""

    def __init__(self, rate: float, capacity: float) -> None:
        self._rate = _positive("rate", rate)
        self._capacity = _positive("capacity", capacity)
        if self._capacity < 1:
            raise ValueError("capacity must be at least 1 token")
        self._tokens = self._capacity
        self._last: Fraction | None = None
        self._last_raw: float | None = None

    @property
    def rate(self) -> float:
        return float(self._rate)

    @property
    def capacity(self) -> float:
        return float(self._capacity)

    def try_acquire(self, now: float) -> Decision:
        now = _timestamp(now)
        if self._last_raw is not None and now < self._last_raw:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last_raw!r}"
            )
        exact_now = _exact(now)
        if self._last is not None:
            elapsed = exact_now - self._last
            self._tokens = min(self._capacity, self._tokens + self._rate * elapsed)
        self._last = exact_now
        self._last_raw = now

        slack = self._rate * _tolerance(now)
        if self._tokens + slack >= 1:
            self._tokens = max(Fraction(0), self._tokens - 1)
            return Decision(now, True, 0.0, float(self._tokens))

        retry = (1 - self._tokens) / self._rate
        return Decision(now, False, float(retry), float(self._tokens))


class SlidingWindowCounter:
    """Sliding-window counter built from two fixed windows."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self._limit = limit
        self._window = _positive("window_s", window_s)
        self._index: int | None = None
        self._previous = 0
        self._current = 0
        self._last_raw: float | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return float(self._window)

    def _estimate(self, elapsed: Fraction) -> Fraction:
        overlap = (self._window - elapsed) / self._window
        return self._previous * overlap + self._current

    def _next_admissible(self, now: Fraction) -> Fraction:
        """Earliest exact time at or after ``now`` where a request is admitted."""
        assert self._index is not None
        window = self._window
        for index, previous, current, start in (
            (self._index, self._previous, self._current, now),
            (self._index + 1, self._current, 0, (self._index + 1) * window),
        ):
            headroom = self._limit - 1 - current
            if headroom < 0:
                continue
            start_elapsed = start - index * window
            if previous * (window - start_elapsed) / window <= headroom:
                return start
            # previous > headroom >= 0 here, so the division is safe.
            return index * window + window * (1 - Fraction(headroom) / previous)
        raise AssertionError("unreachable: next window always has headroom")

    def try_acquire(self, now: float) -> Decision:
        now = _timestamp(now)
        if self._last_raw is not None and now < self._last_raw:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last_raw!r}"
            )
        exact_now = _exact(now)
        self._last_raw = now

        index = math.floor(exact_now / self._window)
        if self._index is None:
            self._index = index
        elif index > self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index

        elapsed = exact_now - self._index * self._window
        estimate = self._estimate(elapsed)
        slack = self._previous * _tolerance(now) / self._window
        if estimate <= self._limit - 1 + slack:
            self._current += 1
            remaining = self._limit - self._estimate(elapsed)
            return Decision(now, True, 0.0, float(max(Fraction(0), remaining)))

        retry_at = self._next_admissible(exact_now)
        remaining = max(Fraction(0), self._limit - estimate)
        return Decision(now, False, float(retry_at - exact_now), float(remaining))


def _summarize(decisions: tuple[Decision, ...]) -> RejectionStats:
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return RejectionStats(total=total, allowed=allowed, denied=denied, rejection_rate=rate)


def _replay(limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]) -> SimulationResult:
    decisions = tuple(limiter.try_acquire(t) for t in timestamps)
    return SimulationResult(decisions=decisions, stats=_summarize(decisions))


def simulate_token_bucket(
    timestamps: Iterable[float], rate: float, capacity: float
) -> SimulationResult:
    """Replay a request trace through a fresh :class:`TokenBucket`."""
    return _replay(TokenBucket(rate, capacity), timestamps)


def simulate_sliding_window(
    timestamps: Iterable[float], limit: int, window_s: float
) -> SimulationResult:
    """Replay a request trace through a fresh :class:`SlidingWindowCounter`."""
    return _replay(SlidingWindowCounter(limit, window_s), timestamps)
