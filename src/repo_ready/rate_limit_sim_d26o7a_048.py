"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) supplied
by the caller; nothing here reads the wall clock, so a given trace always yields
the same decisions.  Every request costs one unit of quota.

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate_per_s`` tokens per second.  A full bucket absorbs a burst of up to
  ``capacity`` requests at the same instant.
* :class:`SlidingWindowCounter` allows at most ``limit`` requests per
  ``window_s`` seconds, estimating the rolling count as the current fixed
  window's count plus the previous window's count weighted by how much of it
  still overlaps the sliding window.

:func:`simulate` replays a trace of timestamps through a limiter and returns a
per-request :class:`Decision` plus aggregate rejection statistics.

Validation is fail-closed: non-positive rates, capacities, limits or windows,
non-finite timestamps and timestamps that go backwards raise ``ValueError``
before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absolute tolerance for float comparisons, so that a request arriving exactly
# ``retry_after_s`` after a denial is not rejected because of rounding error.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it is
    the minimum wait after which the same request would be allowed, assuming no
    other traffic.  ``remaining`` is the quota left after this decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Result of :func:`simulate`."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    """Interface shared by the limiters accepted by :func:`simulate`."""

    @property
    def last_timestamp(self) -> float | None: ...

    def check(self, timestamp: float) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _require_timestamp(timestamp: float, last: float | None) -> float:
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(timestamp):
        raise ValueError("timestamp must be finite")
    if last is not None and timestamp < last:
        raise ValueError("timestamps must be non-decreasing")
    return float(timestamp)


class TokenBucket:
    """Token bucket refilled continuously at ``rate_per_s`` up to ``capacity``.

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
        if self.capacity < 1:
            raise ValueError("capacity must allow at least one request")
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not math.isfinite(initial_tokens) or not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def check(self, timestamp: float) -> Decision:
        t = _require_timestamp(timestamp, self._last)
        if self._last is not None:
            elapsed = t - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = t

        if self._tokens + EPSILON >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Windows are aligned to multiples of ``window_s`` on the timestamp axis.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def _advance(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def check(self, timestamp: float) -> Decision:
        t = _require_timestamp(timestamp, self._last)
        self._advance(t)
        self._last = t

        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        fraction = min(max((t - window_start) / self.window_s, 0.0), 1.0)
        estimate = self._previous * (1.0 - fraction) + self._current

        if estimate + 1.0 <= self.limit + EPSILON:
            self._current += 1
            return Decision(t, True, 0.0, max(0.0, self.limit - estimate - 1.0))
        return Decision(t, False, self._retry_after(t, window_start), max(0.0, self.limit - estimate))

    def _retry_after(self, t: float, window_start: float) -> float:
        if self._current + 1 <= self.limit:
            # The previous window's weight decays within this window; this
            # branch is only reached when ``_previous`` is non-zero.
            needed = 1.0 - (self.limit - self._current - 1) / self._previous
            allowed_at = window_start + needed * self.window_s
        else:
            # Wait for the next window, where the current count becomes the
            # decaying previous count.
            needed = max(0.0, 1.0 - (self.limit - 1) / self._current)
            allowed_at = window_start + (1.0 + needed) * self.window_s
        return max(0.0, allowed_at - t)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and collect its decisions.

    The whole trace is validated before any request is processed, so an
    invalid trace leaves the limiter untouched.
    """
    trace = list(timestamps)
    last = limiter.last_timestamp
    for timestamp in trace:
        last = _require_timestamp(timestamp, last)

    decisions = tuple(limiter.check(timestamp) for timestamp in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
