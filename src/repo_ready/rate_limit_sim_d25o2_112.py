"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven by explicit
float timestamps (seconds); no wall-clock time is ever read:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate`` tokens per second, starting full.  A request costing ``cost``
  tokens is allowed when that many tokens are available, which lets a burst of
  up to ``capacity`` requests through at once.
- :class:`SlidingWindowCounter`: allows at most ``limit`` requests per
  ``window_s`` seconds.  The count is the classic weighted approximation over
  fixed windows: ``previous * (1 - elapsed_fraction) + current``.

Each request yields a :class:`Decision` (allowed flag, ``retry_after_s`` and
the remaining quota).  :func:`simulate_token_bucket` and
:func:`simulate_sliding_window` run a whole trace and return a
:class:`SimulationResult` with aggregate :class:`RejectionStats`.

Invalid parameters, non-finite or negative timestamps and timestamps that go
backwards raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_sliding_window",
    "simulate_token_bucket",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``.

    ``retry_after_s`` is ``0.0`` when allowed, otherwise the seconds from
    ``timestamp`` until the request would be admitted.  ``remaining`` is the
    quota left after the decision (tokens for a bucket, requests for a window).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate stats for a trace."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return number


def _timestamp(value: object, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"timestamp must be finite and >= 0, got {value!r}")
    if previous is not None and number < previous:
        raise ValueError(f"timestamps must be monotonic: {number} < {previous}")
    return number


class TokenBucket:
    """Token bucket that starts full and refills at ``rate`` tokens per second."""

    def __init__(self, rate: float, capacity: float, cost: float = 1.0) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self.cost = _positive(cost, "cost")
        if self.cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {capacity!r}")
        self._tokens = self.capacity
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        """Attempt one request of ``cost`` tokens at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        if self._last is None:
            self._last = now
        else:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._last = now
        if self._tokens + 1e-12 >= self.cost:
            self._tokens = max(0.0, self._tokens - self.cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (self.cost - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)

class SlidingWindowCounter:
    """Allow at most ``limit`` requests per ``window_s`` seconds.

    Uses fixed windows of ``window_s`` seconds and estimates the rolling count as
    ``previous * (1 - elapsed_fraction) + current``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._index is None:
            self._index = index
        elif index > self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index

    def _estimate(self, now: float) -> float:
        start = self._index * self.window_s
        fraction = min(1.0, max(0.0, (now - start) / self.window_s))
        return self._previous * (1.0 - fraction) + self._current

    def _ready_fraction(self, previous: int, current: int) -> float | None:
        """Fraction of a window after which one more request is admitted.

        ``None`` when the window already holds ``limit`` requests, so the
        request must wait for the window to roll over.
        """
        spare = self.limit - current - 1
        if spare < 0:
            return None
        if previous <= spare:
            return 0.0
        return 1.0 - spare / previous

    def _retry_after(self, now: float) -> float:
        """Seconds from ``now`` until one more request would be admitted."""
        start = self._index * self.window_s
        fraction = self._ready_fraction(self._previous, self._current)
        if fraction is None:
            # Wait for the next window, where the current count becomes previous.
            start += self.window_s
            fraction = self._ready_fraction(self._current, 0)
        return max(0.0, start + fraction * self.window_s - now)

    def try_acquire(self, timestamp: float) -> Decision:
        """Attempt one request at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        self._last = now
        self._roll(now)
        estimate = self._estimate(now)
        if estimate + 1.0 <= self.limit + 1e-12:
            self._current += 1
            remaining = max(0.0, self.limit - self._estimate(now))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now), remaining)


def _run(limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]) -> SimulationResult:
    decisions = tuple(limiter.try_acquire(t) for t in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    stats = RejectionStats(total=total, allowed=allowed, denied=denied, rejection_rate=rate)
    return SimulationResult(decisions=decisions, stats=stats)


def simulate_token_bucket(
    timestamps: Iterable[float], *, rate: float, capacity: float, cost: float = 1.0
) -> SimulationResult:
    """Run a request trace through a fresh :class:`TokenBucket`.

    Raises :class:`ValueError` for invalid parameters or a non-monotonic trace.
    """
    return _run(TokenBucket(rate, capacity, cost), timestamps)


def simulate_sliding_window(
    timestamps: Iterable[float], *, limit: int, window_s: float
) -> SimulationResult:
    """Run a request trace through a fresh :class:`SlidingWindowCounter`.

    Raises :class:`ValueError` for invalid parameters or a non-monotonic trace.
    """
    return _run(SlidingWindowCounter(limit, window_s), timestamps)
