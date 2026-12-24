"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) passed
by the caller; nothing here reads the wall clock, so replaying the same trace
always yields the same decisions.

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and admits a request when enough tokens are available, so a
  full bucket absorbs a burst of up to ``capacity`` requests.
* :class:`SlidingWindowCounter` keeps per-window counts and estimates the
  rolling count as ``previous * (1 - elapsed_fraction) + current``, admitting a
  request when the estimate plus its cost stays within ``limit``.

:func:`simulate` replays a trace of timestamps against a limiter and returns
per-request :class:`Decision` records plus aggregate rejection stats.  Invalid
parameters, non-finite timestamps and non-monotonic traces raise
:class:`ValueError` before any limiter state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding in refill arithmetic, e.g. 3 * 0.1 != 0.3.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 for allowed requests; for denied ones it is the
    wait until the same request would be admitted if nothing else arrives.
    ``remaining`` is the capacity left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection stats for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    @property
    def last_timestamp(self) -> float | None: ...

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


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


def _require_cost(cost: float, ceiling: float, ceiling_name: str) -> float:
    cost = _require_positive("cost", cost)
    if cost > ceiling:
        raise ValueError(f"cost {cost} exceeds {ceiling_name} {ceiling}")
    return cost


def _check_monotonic(previous: float | None, timestamp: float) -> None:
    if previous is not None and timestamp < previous:
        raise ValueError(f"timestamp {timestamp} precedes previous timestamp {previous}")


class TokenBucket:
    """Token bucket holding at most ``capacity`` tokens, refilled continuously.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError(f"initial_tokens must be a number, got {initial_tokens!r}")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, {self.capacity}], got {initial_tokens!r}"
                )
            self._tokens = float(initial_tokens)
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_cost(cost, self.capacity, "capacity")
        _check_monotonic(self._last, timestamp)

        if self._last is not None:
            elapsed = timestamp - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = timestamp

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Windows are aligned to multiples of ``window_s``.  The previous window's
    count is weighted by the fraction of it still covered by the rolling
    window ending at the request timestamp.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def _advance(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed_fraction: float) -> float:
        return self._previous * (1.0 - elapsed_fraction) + self._current

    def _retry_after(self, timestamp: float, window_start: float, cost: float) -> float:
        headroom = self.limit - self._current - cost
        if headroom >= -_EPSILON:
            # Only the decaying previous window blocks; wait for it to fade enough.
            needed_fraction = 1.0 - headroom / self._previous
            wait = window_start + needed_fraction * self.window_s - timestamp
        else:
            # The current window alone is too full; it becomes the previous one
            # at the next boundary and must then decay below limit - cost.
            next_start = window_start + self.window_s
            needed_fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
            wait = next_start + needed_fraction * self.window_s - timestamp
        return max(0.0, wait)

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_cost(cost, self.limit, "limit")
        _check_monotonic(self._last, timestamp)

        self._advance(timestamp)
        self._last = timestamp
        window_start = self._window_index * self.window_s
        elapsed_fraction = (timestamp - window_start) / self.window_s
        estimate = self._estimate(elapsed_fraction)

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - self._estimate(elapsed_fraction))
            return Decision(timestamp, True, 0.0, remaining)
        retry_after = self._retry_after(timestamp, window_start, cost)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` timestamps against ``limiter``, one request each.

    The whole trace is validated (finite, non-decreasing, not earlier than the
    limiter's last timestamp) before any request is applied.
    """
    _require_positive("cost", cost)
    timestamps = [_require_timestamp(value) for value in trace]
    previous = limiter.last_timestamp
    for timestamp in timestamps:
        _check_monotonic(previous, timestamp)
        previous = timestamp

    decisions = tuple(limiter.acquire(timestamp, cost) for timestamp in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
