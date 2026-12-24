"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and admits a request when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the window
  ending at the request time.

Each ``request`` call returns a :class:`Decision` with the allow/deny verdict,
how long to wait before the same request would succeed (``retry_after_s``)
and the remaining quota.  :func:`simulate` replays a whole trace and adds
aggregate rejection statistics.  Invalid parameters and non-monotonic
timestamps raise :class:`ValueError` before any state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float drift in refill/decay arithmetic (e.g. 10 * 0.1 != 1.0).
_EPS = 1e-9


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
    total_requests: int
    allowed_count: int
    rejected_count: int
    rejection_rate: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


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


def _require_cost(cost: float, limit: float) -> float:
    cost = _require_positive("cost", cost)
    if cost > limit:
        raise ValueError(f"cost {cost} exceeds limit {limit} and can never be served")
    return cost


class TokenBucket:
    """Token bucket that starts full unless ``initial_tokens`` is given."""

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
                raise ValueError(f"initial_tokens must be a number, got {initial_tokens!r}")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
            tokens = float(initial_tokens)
        self.tokens = tokens
        self.last_timestamp: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_cost(cost, self.capacity)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            raise ValueError(
                f"timestamp {timestamp} precedes previous timestamp {self.last_timestamp}"
            )
        if self.last_timestamp is not None:
            elapsed = timestamp - self.last_timestamp
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self.last_timestamp = timestamp

        if self.tokens + _EPS >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(timestamp, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Fixed windows are aligned to multiples of ``window_s``.  The estimated
    usage at time ``t`` is ``previous * (1 - elapsed / window_s) + current``,
    where ``elapsed`` is the time since the current window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self.window_index: int | None = None
        self.previous_count = 0.0
        self.current_count = 0.0
        self.last_timestamp: float | None = None

    def _advance(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self.window_index is None or index > self.window_index + 1:
            self.previous_count = 0.0
            self.current_count = 0.0
        elif index == self.window_index + 1:
            self.previous_count = self.current_count
            self.current_count = 0.0
        self.window_index = index

    def _estimate(self, timestamp: float) -> float:
        assert self.window_index is not None
        elapsed = timestamp - self.window_index * self.window_s
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self.previous_count * weight + self.current_count

    def _retry_after(self, timestamp: float, cost: float) -> float:
        """Seconds until ``cost`` fits, assuming no further traffic."""
        assert self.window_index is not None
        window_start = self.window_index * self.window_s
        budget = self.limit - cost
        if self.current_count <= budget:
            # Fits later in this window once the previous window decays enough.
            fraction = 1.0 - (budget - self.current_count) / self.previous_count
            ready_at = window_start + self.window_s * fraction
        else:
            # The current window becomes "previous" and must decay to budget.
            fraction = 1.0 - budget / self.current_count
            ready_at = window_start + self.window_s * (1.0 + fraction)
        return max(0.0, ready_at - timestamp)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_cost(cost, self.limit)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            raise ValueError(
                f"timestamp {timestamp} precedes previous timestamp {self.last_timestamp}"
            )
        self.last_timestamp = timestamp
        self._advance(timestamp)

        estimate = self._estimate(timestamp)
        if estimate + cost <= self.limit + _EPS:
            self.current_count += cost
            return Decision(timestamp, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(timestamp, cost)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimate))


def simulate(
    limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the outcome.

    The whole trace is validated first, so a malformed trace raises
    :class:`ValueError` without touching the limiter's state.
    """
    trace = [_require_timestamp(t) for t in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")

    decisions = tuple(limiter.request(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    rate = rejected / len(decisions) if decisions else 0.0
    return SimulationResult(decisions, len(decisions), allowed, rejected, rate)
