"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations are reproducible
and never consult the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and admits a request when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window ending at the request time.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters, non-finite or decreasing timestamps, and request costs a
limiter can never satisfy raise ``ValueError`` before any state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance for float accumulation error when comparing token or count totals.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    cost: float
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


def _require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    return number


class TokenBucket:
    """Token-bucket limiter that starts full unless ``initial_tokens`` is given."""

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
            tokens = float(initial_tokens)
            if not math.isfinite(tokens) or not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Admit or reject a request of ``cost`` tokens at ``timestamp``."""
        now = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be admitted")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")

        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter admitting ``limit`` units per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s``.  The estimated
    usage at time ``t`` is ``previous * (1 - f) + current`` where ``f`` is the
    fraction of the current fixed window elapsed at ``t``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Admit or reject a request of ``cost`` units at ``timestamp``."""
        now = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be admitted")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now

        index = math.floor(now / self.window_s)
        self._advance(index)
        window_start = index * self.window_s
        fraction = (now - window_start) / self.window_s
        estimate = self._previous * (1.0 - fraction) + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, cost, True, 0.0, remaining)
        retry_after = self._retry_at(window_start, cost) - now
        return Decision(now, cost, False, max(0.0, retry_after), max(0.0, self.limit - estimate))

    def _advance(self, index: int) -> None:
        if self._window_index is None:
            self._window_index = index
        elif index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
            self._window_index = index
        elif index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
            self._window_index = index

    def _retry_at(self, window_start: float, cost: float) -> float:
        """Earliest time ``cost`` fits, assuming no further admissions."""
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # Fits in this window once enough of the previous window decays.
            fraction = 1.0 - headroom / self._previous
            return window_start + fraction * self.window_s
        # Must wait for the next window, where the current count decays instead.
        fraction = 1.0 - (self.limit - cost) / self._current
        return window_start + self.window_s + fraction * self.window_s


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[float | tuple[float, float]],
) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and summarise the outcomes.

    Each trace item is a timestamp or a ``(timestamp, cost)`` pair.  The whole
    trace is validated as non-decreasing before any request is replayed, so a
    malformed trace leaves the limiter untouched.
    """
    requests: list[tuple[float, float]] = []
    previous: float | None = None
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("trace entries must be timestamp or (timestamp, cost)")
            timestamp, cost = _require_timestamp(item[0]), _require_positive("cost", item[1])
        else:
            timestamp, cost = _require_timestamp(item), 1.0
        if previous is not None and timestamp < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = timestamp
        requests.append((timestamp, cost))

    decisions = tuple(limiter.request(timestamp, cost) for timestamp, cost in requests)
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
