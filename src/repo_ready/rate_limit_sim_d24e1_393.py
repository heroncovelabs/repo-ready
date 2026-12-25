"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never consult
the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and absorbs bursts up to the bucket size.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window ending at ``now``.  Fixed windows are aligned to multiples of
  ``window_s`` from timestamp zero.

:func:`simulate` replays a request trace against a limiter and returns
per-request decisions plus aggregate rejection statistics.  Invalid
parameters and non-monotonic timestamps fail closed with ``ValueError``; a
trace is validated in full before any request is applied, so a bad trace
never leaves a limiter half-updated.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absolute tolerance for comparing accumulated floats, so a request retried
# exactly ``retry_after_s`` later is not denied by rounding error.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests, otherwise the minimum
    wait after which the same request would be allowed if nothing else
    arrives.  ``remaining`` is the quota left after this decision.
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics of a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    return number


class _Limiter:
    """Shared timestamp/cost validation; subclasses implement ``_apply``."""

    _max_cost: float

    def __init__(self) -> None:
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        """Timestamp of the most recent request, or ``None`` if unused."""
        return self._last

    def _validate(self, now: object, cost: object, last: float | None) -> tuple[float, float]:
        ts = _timestamp(now)
        if last is not None and ts < last:
            raise ValueError("timestamps must be non-decreasing")
        amount = _positive(cost, "cost")
        if amount > self._max_cost:
            raise ValueError("cost exceeds the limiter's maximum quota")
        return ts, amount

    def request(self, now: float, cost: float = 1.0) -> Decision:
        """Decide a request of ``cost`` units arriving at timestamp ``now``."""
        ts, amount = self._validate(now, cost, self._last)
        self._last = ts
        return self._apply(ts, amount)

    def _apply(self, now: float, cost: float) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens, refilled continuously.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        super().__init__()
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            tokens = float(initial_tokens)
            if not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens
        self._refilled_at: float | None = None
        self._max_cost = self.capacity

    @property
    def tokens(self) -> float:
        """Tokens available as of the most recent request."""
        return self._tokens

    def _apply(self, now: float, cost: float) -> Decision:
        if self._refilled_at is not None:
            elapsed = now - self._refilled_at
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._refilled_at = now
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive(limit, "limit")
        self.window_s = _positive(window_s, "window_s")
        self._max_cost = self.limit
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        assert self._window_index is not None
        elapsed = now - self._window_index * self.window_s
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        """Smallest wait until ``estimate + cost <= limit`` with no new traffic."""
        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            # Satisfiable later in this window as the previous weight decays.
            elapsed = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, window_start + elapsed - now)
        # Otherwise wait for the next window, where the current count decays.
        next_start = window_start + self.window_s
        headroom = self.limit - cost
        elapsed = 0.0
        if self._current > headroom:
            elapsed = self.window_s * (1.0 - headroom / self._current)
        return next_start + elapsed - now

    def _apply(self, now: float, cost: float) -> Decision:
        self._roll(now)
        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, cost, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, cost, False, self._retry_after(now, cost), remaining)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[float | tuple[float, float]],
) -> SimulationResult:
    """Replay ``trace`` against ``limiter`` and collect decisions and stats.

    Each trace entry is either a timestamp (cost ``1``) or a
    ``(timestamp, cost)`` pair.  The whole trace is validated before any
    request is applied; timestamps must be non-decreasing and not earlier
    than the limiter's last seen timestamp.
    """
    events: list[tuple[float, float]] = []
    last = limiter.last_timestamp
    for entry in trace:
        if isinstance(entry, tuple):
            if len(entry) != 2:
                raise ValueError("trace entries must be a timestamp or (timestamp, cost)")
            now, cost = entry
        else:
            now, cost = entry, 1.0
        event = limiter._validate(now, cost, last)
        last = event[0]
        events.append(event)

    decisions = tuple(limiter.request(now, cost) for now, cost in events)
    allowed = sum(1 for decision in decisions if decision.allowed)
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
