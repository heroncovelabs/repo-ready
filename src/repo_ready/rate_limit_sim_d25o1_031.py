"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so results never depend on the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per allowed request.
* :class:`SlidingWindowCounter` approximates a rolling window of ``window_s``
  seconds by weighting the previous fixed window's count by the fraction of it
  still overlapping the rolling window, then adding the current window's count.

Denied requests consume nothing.  Every decision reports ``retry_after_s``: the
smallest wait after which the same request would be allowed (``0.0`` when it
was allowed).  :func:`simulate` replays a trace of timestamps through a limiter
and aggregates rejection statistics.

Invalid parameters and out-of-order timestamps fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float error in refill arithmetic, e.g. 0.3 - 0.2 != 0.1.
_EPS = 1e-9


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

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
    max_retry_after_s: float


class Limiter(Protocol):
    def check(self, timestamp: float, cost: float = 1.0) -> Decision: ...


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time travel."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _require_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last!r}"
            )
        self._last = now
        return now


class TokenBucket:
    """Token bucket that starts full unless ``initial_tokens`` is given.

    Refill is measured from the first request's timestamp onwards.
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
            if isinstance(initial_tokens, bool) or not isinstance(
                initial_tokens, (int, float)
            ):
                raise ValueError(
                    f"initial_tokens must be a number, got {initial_tokens!r}"
                )
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError(
                    "initial_tokens must be within [0, capacity], "
                    f"got {initial_tokens!r}"
                )
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def check(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        now = self._clock.advance(timestamp)

        if self._last_refill is not None:
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = now

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` cost units per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s`` from time zero.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, now: float) -> float:
        """Advance fixed windows to ``now``; return the offset into the window."""
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index
        return now - index * self.window_s

    def _estimate(self, offset: float) -> float:
        weight = 1.0 - offset / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, offset: float, cost: float) -> float:
        headroom = self.limit - self._current - cost
        if headroom + _EPS >= 0 and self._previous > 0:
            # The previous window's weight decays enough within this window.
            needed = self.window_s * (1.0 - max(0.0, headroom) / self._previous)
            return max(0.0, needed - offset)
        # Wait for the next window, where the current count becomes "previous".
        until_next = self.window_s - offset
        decay = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return until_next + max(0.0, decay)

    def check(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        now = self._clock.advance(timestamp)

        offset = self._roll(now)
        estimate = self._estimate(offset)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(offset, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay unit-cost requests at ``timestamps`` through ``limiter``."""
    decisions = tuple(limiter.check(ts) for ts in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
