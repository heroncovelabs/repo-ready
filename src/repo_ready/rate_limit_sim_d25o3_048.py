"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller so that simulations are fully
reproducible and never consult the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; each request costs one token, so bursts up to ``capacity``
  are absorbed and the sustained rate is bounded by ``rate_per_s``.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window, and allows at most ``limit`` requests per ``window_s``.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request decisions plus aggregate rejection statistics.  Invalid
parameters and non-monotonic timestamps fail closed with ``ValueError``
before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance for float comparisons so that waiting exactly ``retry_after_s``
# is always enough for the retried request to be allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests and otherwise the
    minimum wait after which the same request would be allowed, assuming no
    other requests arrive in between.  ``remaining`` is the quota left after
    the decision (tokens for a bucket, request allowance for a window).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics for a trace."""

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


class TokenBucket:
    """Token-bucket limiter that starts full at the first request."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 token")
        self._tokens = self.capacity
        self._last: float | None = None

    def check(self, timestamp: float) -> Decision:
        """Decide whether a request at ``timestamp`` is allowed."""
        now = _require_timestamp(timestamp)
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter with windows aligned to multiples of ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def check(self, timestamp: float) -> Decision:
        """Decide whether a request at ``timestamp`` is allowed."""
        now = _require_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(math.floor(now / self.window_s))

        elapsed = now - self._window_index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - (estimate + 1)))
        return Decision(now, False, self._retry_after(elapsed), max(0.0, self.limit - estimate))

    def _advance(self, index: int) -> None:
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        overlap = max(0.0, 1 - elapsed / self.window_s)
        return self._previous * overlap + self._current

    def _retry_after(self, elapsed: float) -> float:
        # Within the current window only the previous window's weight decays.
        headroom = self.limit - self._current - 1
        if headroom >= 0:
            needed = self.window_s * (1 - headroom / self._previous)
            return max(0.0, needed - elapsed)
        # Otherwise wait for the next window, where the current count decays.
        until_next = self.window_s - elapsed
        needed = self.window_s * max(0.0, 1 - (self.limit - 1) / self._current)
        return until_next + needed


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and collect decisions.

    The whole trace is validated before the limiter is touched, so an
    invalid trace raises ``ValueError`` without consuming any quota.
    """
    trace = [_require_timestamp(value) for value in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.check(timestamp) for timestamp in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
