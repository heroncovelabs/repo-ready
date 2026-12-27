"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds);
no wall-clock source is ever read:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills at ``rate``
  tokens per second.  Each admitted request spends one token, so a full bucket
  absorbs a burst of ``capacity`` requests before throttling to ``rate``.
* :class:`SlidingWindowCounter` keeps two fixed windows of ``window_s`` seconds.
  The estimate at time ``t`` is
  ``previous * (1 - elapsed_fraction) + current``, where ``previous`` and
  ``current`` are the admitted counts of the previous and current window.
  A request is admitted while the estimate plus one stays within ``limit``.

Every decision carries ``allowed``, ``retry_after_s`` (``0.0`` when allowed,
otherwise a strictly positive delay after which a retry at ``now +
retry_after_s`` is admitted), and ``remaining`` (headroom after the decision).

Float tolerance
---------------
Repeated float additions and divisions drift by a few ulps (ten refills of
``0.1`` sum to ``0.9999999999999999``), and timestamps far from zero have a
coarse ulp.  Admission therefore allows ``_TOKEN_TOL`` of slack in count
units, and elapsed time is padded by ``_time_slack(t)`` (a few ulps of the
timestamp).  The padding is far below any meaningful time resolution.

Validation is fail-closed: invalid parameters, non-finite or non-numeric
timestamps, and non-monotonic traces raise :class:`ValueError`.  Only the
Python standard library is used.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = [
    "Decision",
    "SimulationReport",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

_TOKEN_TOL = 1e-9
_SLACK_ULPS = 8.0


def _time_slack(t: float) -> float:
    """Seconds of padding that absorb float rounding at timestamp ``t``."""
    return _SLACK_ULPS * sys.float_info.epsilon * max(1.0, abs(t))


def _check_timestamp(value: object, name: str = "timestamp") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    t = float(value)
    if not math.isfinite(t):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return t


def _check_positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return v


@dataclass(frozen=True)
class Decision:
    """Outcome of one admission attempt at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float


class TokenBucket:
    """Token bucket refilled continuously at ``rate`` tokens per second.

    The bucket starts with ``initial_tokens`` (default: full) at ``start_time``.
    """

    def __init__(
        self,
        rate: float,
        capacity: float,
        initial_tokens: float | None = None,
        start_time: float = 0.0,
    ) -> None:
        self.rate = _check_positive(rate, "rate")
        self.capacity = _check_positive(capacity, "capacity")
        if self.capacity < 1.0:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        if initial_tokens is None:
            initial = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError(f"initial_tokens must be a real number, got {initial_tokens!r}")
            if not 0.0 <= float(initial_tokens) <= self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity], got {initial_tokens!r}"
                )
            initial = float(initial_tokens)
        self._tokens = initial
        self._last = _check_timestamp(start_time, "start_time")

    @property
    def last_timestamp(self) -> float:
        return self._last

    def _refill(self, now: float) -> None:
        if now < self._last:
            raise ValueError(f"timestamps must be monotonic: {now!r} < {self._last!r}")
        elapsed = (now - self._last) + _time_slack(now)
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

    def try_acquire(self, now: float) -> Decision:
        """Admit or deny one request arriving at ``now``."""
        now = _check_timestamp(now, "now")
        self._refill(now)
        if self._tokens + _TOKEN_TOL >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)
        deficit = 1.0 - self._tokens
        retry = deficit / self.rate
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float, start_time: float = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _check_positive(window_s, "window_s")
        self._last = _check_timestamp(start_time, "start_time")
        self._index: int | None = None
        self._previous = 0
        self._current = 0

    @property
    def last_timestamp(self) -> float:
        return self._last

    def _advance(self, now: float) -> None:
        if now < self._last:
            raise ValueError(f"timestamps must be monotonic: {now!r} < {self._last!r}")
        self._last = now
        index = math.floor(now / self.window_s)
        if self._index is None:
            self._index = index
        elif index > self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index

    def _fraction(self, now: float) -> float:
        assert self._index is not None
        start = self._index * self.window_s
        frac = (now - start + _time_slack(now)) / self.window_s
        return min(1.0, max(0.0, frac))

    def _estimate(self, now: float) -> float:
        return self._previous * (1.0 - self._fraction(now)) + self._current

    def _retry_after(self, now: float) -> float:
        """Seconds until a request at ``now`` would be admitted, assuming no other admissions."""
        assert self._index is not None
        w = self._index
        window = self.window_s
        headroom = self.limit - self._current - 1  # >= 0 means the current window can help
        target: float
        if headroom >= 0 and self._previous > 0:
            f_star = 1.0 - headroom / self._previous
            if f_star < 1.0:
                target = (w + f_star) * window
            else:
                target = (w + 1) * window
        elif headroom >= 0:
            target = (w + 1) * window
        else:
            # Current window alone already fills the limit; it only rolls into the
            # previous slot once the next window starts and only drops out after two.
            target = (w + 2) * window
        retry = target - now
        if retry <= 0.0:
            retry = math.ulp(now) if now else sys.float_info.min
        return retry

    def try_acquire(self, now: float) -> Decision:
        """Admit or deny one request arriving at ``now``."""
        now = _check_timestamp(now, "now")
        self._advance(now)
        if self._estimate(now) + 1.0 <= self.limit + _TOKEN_TOL:
            self._current += 1
            remaining = max(0.0, self.limit - self._estimate(now))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - self._estimate(now))
        return Decision(now, False, self._retry_after(now), remaining)


def simulate(limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]) -> SimulationReport:
    """Run ``timestamps`` (non-decreasing, finite) through ``limiter``.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter unchanged.
    """
    trace: Sequence[float] = [_check_timestamp(t) for t in timestamps]
    previous = limiter.last_timestamp
    for t in trace:
        if t < previous:
            raise ValueError(f"trace timestamps must be monotonic: {t!r} < {previous!r}")
        previous = t
    decisions = tuple(limiter.try_acquire(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationReport(decisions, total, allowed, denied, rate)
