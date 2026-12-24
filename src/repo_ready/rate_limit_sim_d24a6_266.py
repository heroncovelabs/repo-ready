"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never consult the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; a request is allowed when enough tokens are available.
* :class:`SlidingWindowCounter` keeps per-window counts for fixed windows
  aligned to multiples of ``window_s`` and approximates the sliding count as
  ``previous * (1 - elapsed_fraction) + current``.

:func:`simulate` replays a (possibly bursty) trace of request timestamps
through a limiter and returns per-request decisions together with aggregate
rejection statistics.

All inputs are validated fail-closed: non-positive rates, capacities, limits
or windows, non-finite values, request costs larger than the limiter could
ever admit, and timestamps that go backwards raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float drift from accumulating many small refills, so a
# request retried exactly ``retry_after_s`` later is reliably admitted.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied ones it is
    the shortest wait after which the same request would be admitted,
    assuming no other requests arrive meanwhile.  ``remaining`` is the
    quota left after the decision (tokens for a bucket, request slots for a
    sliding window).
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
    rejected: int
    rejection_rate: float
    max_consecutive_rejections: int


class Limiter(Protocol):
    def acquire(self, now: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("timestamp must be a non-negative finite number")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, now: float) -> float:
        now = _require_timestamp(now)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket refilling ``rate_per_s`` tokens per second up to ``capacity``.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not math.isfinite(initial_tokens) or not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def acquire(self, now: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        now = self._clock.advance(now)
        if self._last_refill is not None:
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter admitting ``limit`` units per ``window_s``.

    Windows are aligned to multiples of ``window_s``.  The effective count at
    time ``t`` is ``previous * (1 - (t - window_start) / window_s) + current``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, now: float) -> float:
        """Advance window counters to ``now``; return elapsed time in window."""
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index
        return now - index * self.window_s

    def _estimate(self, elapsed: float) -> float:
        return self._previous * (1.0 - elapsed / self.window_s) + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # Admissible later in this window once the previous window's
            # weighted share decays enough (previous > 0 here, else allowed).
            target = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, target - elapsed)
        # Must wait for the next window, where the current count becomes the
        # decaying previous share.
        wait_next = self.window_s - elapsed
        decay = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return wait_next + max(0.0, decay)

    def acquire(self, now: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        now = self._clock.advance(now)
        elapsed = self._roll(now)
        estimate = self._estimate(elapsed)

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - self._estimate(elapsed))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(elapsed, cost), remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the outcome.

    The whole trace is validated before any request is applied, so an
    invalid or non-monotonic trace raises ``ValueError`` without mutating
    the limiter.
    """
    cost = _require_positive("cost", cost)
    trace = [_require_timestamp(ts) for ts in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = []
    streak = 0
    max_streak = 0
    for ts in trace:
        decision = limiter.acquire(ts, cost)
        decisions.append(decision)
        streak = 0 if decision.allowed else streak + 1
        max_streak = max(max_streak, streak)

    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_consecutive_rejections=max_streak,
    )
