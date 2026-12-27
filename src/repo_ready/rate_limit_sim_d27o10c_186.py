"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven only by
explicit float timestamps (no wall-clock access):

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate_per_s`` tokens per second.  Each admitted request costs one token,
  so a full bucket absorbs a burst of ``capacity`` requests.
- :class:`SlidingWindowCounter`: allows ``limit`` requests per fixed window of
  ``window_s`` seconds.  The estimated count is the previous window's count
  times the share of it still overlapping the sliding window, plus the count
  admitted in the current window.

Every decision reports ``allowed``, ``retry_after_s`` (``0.0`` when allowed,
otherwise a strictly positive wait after which the same request is admitted)
and ``remaining`` (the budget left after the decision).

Float arithmetic is made exact enough for quota boundaries with a small,
documented tolerance: a request that returns after exactly ``retry_after_s``
is admitted, and ten refills of ``0.1`` yield one whole token.

Invalid parameters and non-monotonic timestamps raise :class:`ValueError`
(fail-closed); nothing is silently clamped.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
    "validate_trace",
]

# Absolute tolerance, in tokens/requests, absorbing accumulated float error.
TOKEN_EPS = 1e-9
# Number of float ulps of timestamp error tolerated when comparing times.
_TIME_ULPS = 8.0


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(name: str, value: object) -> float:
    result = _check_number(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _time_tol(t: float) -> float:
    """Seconds of timestamp rounding error tolerated around ``t``."""
    return _TIME_ULPS * math.ulp(max(1.0, abs(t)))


def _check_time(t: object, last: float | None) -> float:
    timestamp = _check_number("timestamp", t)
    if last is not None and timestamp < last:
        raise ValueError(
            f"timestamps must be monotonic: {timestamp!r} < previous {last!r}"
        )
    return timestamp


def validate_trace(timestamps: Iterable[object]) -> tuple[float, ...]:
    """Return ``timestamps`` as floats, failing closed on invalid input.

    Every timestamp must be a finite real number and the sequence must be
    non-decreasing.
    """
    result: list[float] = []
    for raw in timestamps:
        result.append(_check_time(raw, result[-1] if result else None))
    return tuple(result)


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucket:
    """Token-bucket limiter with explicit-time refill.

    ``initial_tokens`` defaults to a full bucket.  ``start_time`` is the clock
    origin; timestamps may not go backwards.
    """

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        *,
        initial_tokens: float | None = None,
        start_time: float = 0.0,
    ) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if self.capacity < 1.0:
            raise ValueError(
                f"capacity must be at least 1 token, got {capacity!r}"
            )
        if initial_tokens is None:
            tokens = self.capacity
        else:
            tokens = _check_number("initial_tokens", initial_tokens)
            if not 0.0 <= tokens <= self.capacity:
                raise ValueError(
                    "initial_tokens must be within [0, capacity], "
                    f"got {initial_tokens!r}"
                )
        self._tokens = tokens
        self._last = _check_number("start_time", start_time)

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def allow(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp``."""
        t = _check_time(timestamp, self._last)
        elapsed = t - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = t

        tol = TOKEN_EPS + self.rate_per_s * _time_tol(t)
        if self._tokens + tol >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(t, True, 0.0, self._tokens)

        deficit = 1.0 - self._tokens
        return Decision(t, False, deficit / self.rate_per_s, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter with explicit-time windows.

    At most ``limit`` requests are admitted per ``window_s`` seconds, measured
    by the sliding estimate ``previous * overlap + current``.  Windows are
    ``[k * window_s, (k + 1) * window_s)``.
    """

    def __init__(
        self,
        limit: float,
        window_s: float,
        *,
        start_time: float = 0.0,
    ) -> None:
        self.limit = _positive("limit", limit)
        if self.limit < 1.0:
            raise ValueError(f"limit must be at least 1 request, got {limit!r}")
        self.window_s = _positive("window_s", window_s)
        self._last = _check_number("start_time", start_time)
        self._index = self._window_of(self._last)
        self._current = 0
        self._previous = 0

    # -- window geometry -------------------------------------------------

    def _boundary(self, k: int) -> float:
        return k * self.window_s

    def _window_of(self, t: float) -> int:
        """Largest ``k`` with ``boundary(k) <= t``, consistent with boundaries."""
        k = math.floor(t / self.window_s)
        while self._boundary(k + 1) <= t:
            k += 1
        while self._boundary(k) > t:
            k -= 1
        return k

    def _advance(self, t: float) -> None:
        k = self._window_of(t)
        if k == self._index:
            return
        if k == self._index + 1:
            self._previous = self._current
        else:
            self._previous = 0
        self._current = 0
        self._index = k

    def _overlap(self, t: float) -> float:
        """Fraction of the previous window still inside the sliding window."""
        frac = (t - self._boundary(self._index)) / self.window_s
        frac = min(1.0, max(0.0, frac))
        return 1.0 - frac

    # -- public API ------------------------------------------------------

    @property
    def count_current(self) -> int:
        """Requests admitted in the current fixed window."""
        return self._current

    @property
    def count_previous(self) -> int:
        """Requests admitted in the previous fixed window."""
        return self._previous

    def allow(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp``."""
        t = _check_time(timestamp, self._last)
        self._advance(t)
        self._last = t

        overlap = self._overlap(t)
        estimate = self._previous * overlap + self._current
        tol = TOKEN_EPS + (self._previous / self.window_s) * _time_tol(t)

        if estimate + 1.0 <= self.limit + tol:
            self._current += 1
            remaining = max(0.0, self.limit - (estimate + 1.0))
            return Decision(t, True, 0.0, remaining)

        remaining = max(0.0, self.limit - estimate)
        return Decision(t, False, self._retry_after(t), remaining)

    def _retry_after(self, t: float) -> float:
        """Seconds from ``t`` until the next request would be admitted."""
        k = self._index
        if self._current + 1 <= self.limit:
            # Current window still has room; wait for the previous window's
            # contribution to decay far enough within this window.
            ratio = (self.limit - 1.0 - self._current) / self._previous
            ready = self._boundary(k) + self.window_s * (1.0 - ratio)
            ready = min(ready, self._boundary(k + 1))
        else:
            # Current window is full; it becomes the previous window at the
            # next boundary, and decays from there.
            ratio = (self.limit - 1.0) / self._current
            ready = self._boundary(k + 1) + self.window_s * (1.0 - ratio)
        return max(ready - t, 0.0)


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int

    @property
    def rejection_rate(self) -> float:
        """Rejected share of all requests (``0.0`` for an empty trace)."""
        return self.rejected / self.total if self.total else 0.0


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[object],
) -> SimulationResult:
    """Run a monotonic request trace through ``limiter``.

    ``timestamps`` is validated up front (finite, non-decreasing), so a
    malformed trace raises :class:`ValueError` before any request is decided.
    """
    trace = validate_trace(timestamps)
    decisions = tuple(limiter.allow(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=total - allowed,
    )
