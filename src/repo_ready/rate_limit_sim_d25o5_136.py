"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller; nothing here reads the wall clock, so a
given trace always produces the same decisions.

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``.  A burst of up to ``capacity`` requests is
  absorbed immediately, after which requests are admitted at the refill rate.
* :class:`SlidingWindowCounter` approximates a sliding window of
  ``window_s`` seconds by weighting the previous fixed window's count by how
  much of it still overlaps the sliding window, plus the current window's
  count.  Windows are aligned to multiples of ``window_s``.

:func:`simulate` replays a trace of request timestamps (optionally with
per-request costs) through a limiter and returns per-request decisions plus
aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, Union

# Tolerance absorbing float rounding so that retrying exactly at
# ``timestamp + retry_after_s`` is admitted.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the capacity left after the decision (tokens for a token
    bucket, estimated free slots for a sliding window).  ``retry_after_s`` is
    ``0.0`` for allowed requests, otherwise the minimum wait after which the
    same request would be admitted if no other requests arrive.
    """

    timestamp: float
    cost: float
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


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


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
    """Token-bucket limiter refilling continuously at ``rate_per_s``.

    The bucket starts full unless ``initial_tokens`` is given; refilling
    starts from the first request's timestamp.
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
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Refill up to ``timestamp`` and try to take ``cost`` tokens."""
        t = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None and t < self._last:
            raise ValueError("timestamps must be non-decreasing")

        if self._last is not None:
            elapsed = t - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = t

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter admitting ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._window_start: float | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if self._window_index is not None and index > self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0.0
            self._current = 0.0
        self._window_index = index
        self._window_start = index * self.window_s

    def _estimate(self, t: float) -> float:
        assert self._window_start is not None
        overlap = 1.0 - (t - self._window_start) / self.window_s
        return self._previous * overlap + self._current

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Admit ``cost`` units at ``timestamp`` if the weighted count allows it."""
        t = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self._last is not None and t < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = t
        self._advance(t)

        estimate = self._estimate(t)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(t, cost, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(t, cost, False, self._retry_after(t, cost), max(0.0, self.limit - estimate))

    def _retry_after(self, t: float, cost: float) -> float:
        assert self._window_start is not None
        window_end = self._window_start + self.window_s
        budget = self.limit - cost
        if self._current <= budget:
            # Admissible later in this window once the previous window's
            # weight has decayed enough: previous * (1 - e / w) <= slack.
            slack = budget - self._current
            elapsed = self.window_s * (1.0 - slack / self._previous)
            return max(0.0, self._window_start + elapsed - t)
        # Must wait for the next window, where the current count becomes the
        # decaying previous count: current * (1 - e / w) <= budget.
        elapsed = self.window_s * (1.0 - budget / self._current)
        return window_end + elapsed - t


TraceItem = Union[float, tuple[float, float]]


def simulate(limiter: Limiter, trace: Iterable[TraceItem]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and summarise the decisions.

    Each trace item is a timestamp (cost ``1``) or a ``(timestamp, cost)``
    pair.  The whole trace is validated as non-decreasing before any request
    reaches the limiter.
    """
    requests: list[tuple[float, float]] = []
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("trace pairs must be (timestamp, cost)")
            timestamp, cost = item
        else:
            timestamp, cost = item, 1.0
        t = _require_timestamp(timestamp)
        _require_positive("cost", cost)
        if requests and t < requests[-1][0]:
            raise ValueError("trace timestamps must be non-decreasing")
        requests.append((t, cost))

    decisions = tuple(limiter.request(t, cost) for t, cost in requests)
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
