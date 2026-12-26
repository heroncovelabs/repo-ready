"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Both limiters are driven entirely by explicit float
timestamps (seconds on any monotonic clock chosen by the caller); nothing reads
the wall clock, so identical traces always produce identical decisions.

- :class:`TokenBucket` refills ``rate`` tokens per second up to ``capacity``.
  It starts full, so a burst of up to ``capacity`` requests is absorbed at once.
- :class:`SlidingWindowCounter` allows at most ``limit`` requests (by cost)
  within any window of ``window_s`` seconds ending at the current request.

Each ``request(timestamp, cost=1.0)`` returns a :class:`Decision` with the
allow/deny outcome, ``retry_after_s`` (0 when allowed, otherwise the seconds
until the request would succeed) and ``remaining`` capacity after the call.

:func:`simulate_trace` replays a whole trace and aggregates rejection stats.

Invalid parameters, non-finite or non-numeric timestamps, and timestamps that
go backwards raise :class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]

# Tolerance absorbing float rounding when refilling tokens over many small steps.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    allowed: int
    rejected: int
    rejection_rate: float
    longest_retry_after_s: float


def _positive(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _timestamp(value: object, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a finite number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be a finite number, got {value!r}")
    t = float(value)
    if previous is not None and t < previous:
        raise ValueError(f"timestamps must be non-decreasing: {t} follows {previous}")
    return t


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens/s, holding at most ``capacity``."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to spend ``cost`` tokens at ``timestamp``.

        Raises :class:`ValueError` when ``cost`` is not positive, exceeds the
        capacity (it could never be allowed), or the timestamp is invalid or
        earlier than the previous request.
        """
        cost = _positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        t = _timestamp(timestamp, self._last)
        if self._last is not None:
            elapsed = t - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = t

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` cost units within any trailing ``window_s`` window.

    Accepted requests are kept as an exact log, so the window slides with each
    request.  A request at ``t`` sees every accepted request with timestamp
    ``> t - window_s``.  Denied requests are not recorded.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._log: deque[tuple[float, float]] = deque()
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to record ``cost`` units at ``timestamp``.

        Raises :class:`ValueError` when ``cost`` is not positive, exceeds the
        limit, or the timestamp is invalid or earlier than the previous request.
        """
        cost = _positive(cost, "cost")
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        t = _timestamp(timestamp, self._last)
        self._last = t

        while self._log and t - self._log[0][0] >= self.window_s:
            self._log.popleft()
        used = sum(c for _, c in self._log)

        if used + cost <= self.limit + _EPSILON:
            self._log.append((t, cost))
            remaining = max(0.0, self.limit - used - cost)
            return Decision(t, True, 0.0, remaining)
        # The oldest live entry must expire before enough units free up.
        # Expiring entries in order, find the first one whose removal suffices.
        freed = used
        retry_after = self.window_s
        for ts, c in self._log:
            freed -= c
            if freed + cost <= self.limit + _EPSILON:
                retry_after = ts + self.window_s - t
                break
        return Decision(t, False, max(0.0, retry_after), 0.0)


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
    costs: Iterable[float] | None = None,
) -> SimulationResult:
    """Replay ``timestamps`` (and optional per-request ``costs``) through ``limiter``.

    ``costs``, when given, must match ``timestamps`` in length; each defaults to
    1.0.  Returns every decision in order plus aggregate rejection statistics.
    An empty trace yields zero counts and a rejection rate of 0.0.
    """
    times = list(timestamps)
    if costs is None:
        unit_costs: list[float] = [1.0] * len(times)
    else:
        unit_costs = list(costs)
        if len(unit_costs) != len(times):
            raise ValueError(
                f"costs length {len(unit_costs)} does not match timestamps length {len(times)}"
            )
    decisions = tuple(
        limiter.request(t, c) for t, c in zip(times, unit_costs)
    )
    allowed = sum(d.allowed for d in decisions)
    rejected = len(decisions) - allowed
    rate = rejected / len(decisions) if decisions else 0.0
    longest = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    return SimulationResult(decisions, allowed, rejected, rate, longest)
