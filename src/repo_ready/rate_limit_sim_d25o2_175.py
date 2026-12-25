"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds) passed
by the caller; nothing reads the wall clock, so a given trace always produces
the same decisions.  Every request costs exactly one unit of quota.

* :class:`TokenBucket` starts full, refills continuously at ``rate_per_s`` and
  holds at most ``capacity`` tokens, so bursts up to ``capacity`` are absorbed.
* :class:`SlidingWindowCounter` keeps per-window counts and estimates the load
  over the trailing window as ``previous * overlap + current``, admitting a
  request while that estimate stays within ``limit``.

:func:`simulate` replays a trace of timestamps through a limiter and returns
per-request decisions plus aggregate rejection statistics.  Invalid parameters
and non-monotonic or non-finite timestamps raise :class:`ValueError` before any
limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absorbs float rounding so e.g. 10 refills of 0.1 tokens count as one token.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 for allowed requests, otherwise the delay after
    ``timestamp`` until the same request would be admitted.  ``remaining`` is
    the quota left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


def _require_positive(name: str, value: float, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value <= 0 or value < minimum:
        bound = f">= {minimum:g}" if minimum else "positive"
        raise ValueError(f"{name} must be finite and {bound}")
    return value


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return value


class _Limiter:
    def __init__(self) -> None:
        self._last_ts: float | None = None

    def _advance(self, timestamp: float) -> float:
        timestamp = _require_timestamp(timestamp)
        if self._last_ts is not None and timestamp < self._last_ts:
            raise ValueError(
                f"timestamp {timestamp!r} precedes previous {self._last_ts!r}"
            )
        return timestamp

    @property
    def last_timestamp(self) -> float | None:
        return self._last_ts

    def acquire(self, timestamp: float) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Bucket of ``capacity`` tokens refilled at ``rate_per_s``; starts full."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        # A bucket that cannot hold one token would deny every request.
        self.capacity = _require_positive("capacity", capacity, minimum=1.0)
        self._tokens = self.capacity

    def acquire(self, timestamp: float) -> Decision:
        timestamp = self._advance(timestamp)
        if self._last_ts is not None:
            elapsed = timestamp - self._last_ts
            self._tokens = min(
                self.capacity, self._tokens + elapsed * self.rate_per_s
            )
        self._last_ts = timestamp

        if self._tokens + _EPS >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """At most ``limit`` requests per trailing ``window_s``, approximated by
    weighting the previous fixed window's count by its remaining overlap."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit, minimum=1.0)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0

    def _roll(self, timestamp: float) -> float:
        """Shift counts into the window holding ``timestamp``; return how far
        into that window ``timestamp`` lies, as a fraction in [0, 1)."""
        index = math.floor(timestamp / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index
        window_start = index * self.window_s
        return min(1.0, max(0.0, (timestamp - window_start) / self.window_s))

    def _estimate(self, fraction: float) -> float:
        return self._previous * (1.0 - fraction) + self._current

    def _retry_after(self, fraction: float) -> float:
        # Earliest window fraction f where previous * (1 - f) + current + 1
        # fits the limit, first in this window, else in the next one.
        headroom = self.limit - self._current - 1.0
        if headroom + _EPS >= 0 and self._previous > 0:
            target = 1.0 - headroom / self._previous
            return (target - fraction) * self.window_s
        headroom = self.limit - 1.0
        target = (
            max(0.0, 1.0 - headroom / self._current) if self._current else 0.0
        )
        return (1.0 - fraction + target) * self.window_s

    def acquire(self, timestamp: float) -> Decision:
        timestamp = self._advance(timestamp)
        self._last_ts = timestamp
        fraction = self._roll(timestamp)

        estimate = self._estimate(fraction)
        if estimate + 1.0 <= self.limit + _EPS:
            self._current += 1
            remaining = max(0.0, self.limit - self._estimate(fraction))
            return Decision(timestamp, True, 0.0, remaining)
        retry_after = max(0.0, self._retry_after(fraction))
        remaining = max(0.0, self.limit - estimate)
        return Decision(timestamp, False, retry_after, remaining)


def simulate(limiter: _Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` (non-decreasing, finite) through ``limiter``.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter state unchanged.
    """
    trace = [_require_timestamp(ts) for ts in timestamps]
    previous = limiter.last_timestamp
    for ts in trace:
        if previous is not None and ts < previous:
            raise ValueError(f"trace is not monotonic at timestamp {ts!r}")
        previous = ts

    decisions = tuple(limiter.acquire(ts) for ts in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
