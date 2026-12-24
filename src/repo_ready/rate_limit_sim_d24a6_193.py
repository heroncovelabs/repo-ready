"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller -- no wall clock is ever consulted:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per allowed request.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by the fraction of it still overlapping the
  sliding window, plus the current fixed window's count.

Every request yields a :class:`Decision` with the allow/deny verdict, the
``retry_after_s`` delay until the same request would be allowed (``0.0`` when
allowed) and the ``remaining`` quota after the decision.  :func:`simulate`
replays a whole trace and aggregates rejection statistics.

Invalid parameters and non-monotonic or non-finite timestamps fail closed with
:class:`ValueError` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Tolerance absorbing float rounding in refill and window-weight arithmetic.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request against a limiter."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for one trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _Limiter:
    """Shared timestamp bookkeeping for the concrete limiters."""

    def __init__(self) -> None:
        self._last_t: float | None = None

    def _advance(self, timestamp: float) -> float:
        t = _require_timestamp(timestamp)
        if self._last_t is not None and t < self._last_t:
            raise ValueError("timestamps must be non-decreasing")
        self._last_t = t
        return t

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket starting full unless ``initial_tokens`` is given."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        super().__init__()
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(
                initial_tokens, (int, float)
            ):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
            self._tokens = float(initial_tokens)

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        previous = self._last_t
        t = self._advance(timestamp)
        if previous is not None:
            refill = (t - previous) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        if self._tokens + EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, t: float) -> float:
        """Align counters with ``t``; return elapsed fraction of its window."""
        index = math.floor(t / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index
        return (t - index * self.window_s) / self.window_s

    def _estimate(self, fraction: float) -> float:
        return self._previous * (1.0 - fraction) + self._current

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        t = self._advance(timestamp)
        fraction = self._roll(t)
        estimate = self._estimate(fraction)
        if estimate + cost <= self.limit + EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - self._estimate(fraction))
            return Decision(t, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(t, False, self._retry_after(t, fraction, cost), remaining)

    def _retry_after(self, t: float, fraction: float, cost: float) -> float:
        """Delay until ``cost`` fits, assuming no further traffic arrives."""
        window_start = t - fraction * self.window_s
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            # Wait for the previous window's weight to decay within this window.
            needed = 1.0 - headroom / self._previous
            return max(0.0, window_start + needed * self.window_s - t)
        # The current window alone is too full: the next window inherits it as
        # its previous count, which then decays until ``cost`` fits.
        needed = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return window_start + (1.0 + needed) * self.window_s - t


def simulate(
    limiter: _Limiter, trace: Sequence[float], cost: float = 1.0
) -> SimulationResult:
    """Replay ``trace`` timestamps against ``limiter`` and aggregate results.

    The whole trace is validated before the limiter is touched, so a bad trace
    leaves the limiter state unchanged.
    """
    timestamps = [_require_timestamp(t) for t in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    _require_positive("cost", cost)

    decisions = tuple(limiter.request(t, cost) for t in timestamps)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
