"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds); they
never read the wall clock, so replaying the same trace always yields the same
decisions.  Every request costs one unit of quota.

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, never exceeding capacity.
* :class:`SlidingWindowCounter` keeps fixed-window counts and estimates the
  rolling count as ``previous * (1 - elapsed / window_s) + current``.

``simulate`` replays a trace of timestamps through a limiter and returns the
per-request decisions plus aggregate rejection statistics.  Invalid parameters
and non-finite or decreasing timestamps raise :class:`ValueError` before any
state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Tolerance for float comparisons so that retrying exactly ``retry_after_s``
# later is admitted despite rounding in the refill/decay arithmetic.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied ones it is
    the wait until the same request would be admitted.  ``remaining`` is the
    quota left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Result of :func:`simulate`."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _require_positive(name: str, value: float, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0 or value < minimum:
        bound = f"at least {minimum:g}" if minimum else "positive"
        raise ValueError(f"{name} must be finite and {bound}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _Limiter:
    """Shared monotonic-clock bookkeeping."""

    def __init__(self) -> None:
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        """Timestamp of the most recent request, or ``None`` if none yet."""
        return self._last

    def _advance(self, now: float) -> float:
        now = _require_timestamp(now)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now

    def acquire(self, now: float) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity, minimum=1.0)
        self._tokens = self.capacity

    def acquire(self, now: float) -> Decision:
        previous = self._last
        now = self._advance(now)
        if previous is not None:
            refill = (now - previous) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        if self._tokens + _EPSILON >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter admitting about ``limit`` requests per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit, minimum=1.0)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0

    def _roll(self, now: float) -> int:
        """Shift counts into the window containing ``now`` and return its index."""
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index
        return index

    def _retry_after(self, elapsed: float) -> float:
        headroom = self.limit - 1.0
        if self._current <= headroom + _EPSILON:
            # Admissible later in this window once the previous count decays.
            needed = self.window_s * (1.0 - (headroom - self._current) / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes "previous".
        needed = self.window_s * (1.0 - headroom / self._current)
        return (self.window_s - elapsed) + max(0.0, needed)

    def acquire(self, now: float) -> Decision:
        now = self._advance(now)
        elapsed = now - self._roll(now) * self.window_s
        weight = 1.0 - elapsed / self.window_s
        estimate = self._previous * weight + self._current
        if estimate + 1.0 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1.0))
        retry_after = self._retry_after(elapsed)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: _Limiter, trace: Sequence[float]) -> SimulationReport:
    """Replay ``trace`` (request timestamps) through ``limiter``.

    The whole trace is validated before any request is processed, so an
    invalid trace raises :class:`ValueError` without mutating the limiter.
    """
    timestamps = [_require_timestamp(value) for value in trace]
    last = limiter.last_timestamp
    for value in timestamps:
        if last is not None and value < last:
            raise ValueError("timestamps must be non-decreasing")
        last = value
    decisions = tuple(limiter.acquire(value) for value in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationReport(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
