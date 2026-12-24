"""Deterministic token-bucket and sliding-window-counter simulators for API quotas.

Both limiters are driven only by explicit timestamps in seconds; nothing reads
the wall clock.  Timestamps must be finite and non-decreasing.

* :class:`TokenBucket` starts full, holds at most ``capacity`` tokens and
  refills continuously at ``refill_rate`` tokens per second.
* :class:`SlidingWindowCounter` counts allowed cost in fixed windows aligned
  to multiples of ``window_s`` and estimates the sliding-window usage as
  ``previous * (1 - elapsed_fraction) + current``.

:meth:`allow` decides one request and :func:`simulate_trace` replays a whole
trace into a :class:`SimulationReport`.  Denied requests consume no quota.
``retry_after_s`` is the wait after which the same request would be admitted
if no other request were allowed in between.

All invalid parameters and inputs raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass

# Absorbs float rounding, e.g. a refill that yields 0.9999999999999999 tokens.
_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Decision:
    """The outcome of one request.

    ``remaining`` is the quota left right after the decision and
    ``retry_after_s`` is 0.0 for allowed requests.
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions and aggregate rejection statistics of a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    allowed_cost: float
    rejected_cost: float
    max_retry_after_s: float
    longest_rejection_streak: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["decisions"] = [decision.to_dict() for decision in self.decisions]
        return data


class _Limiter:
    """Shared input validation and request handling."""

    def __init__(self, max_cost: float) -> None:
        self._max_cost = max_cost
        self._last_seen = -math.inf

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide a request of ``cost`` units arriving at ``timestamp``.

        Raises ``ValueError``, leaving the limiter unchanged, for a timestamp
        that is not finite or runs backwards, or for a cost that is not
        positive or exceeds the quota (it could never be admitted).
        """
        now, cost = self._check(timestamp, cost, self._last_seen)
        self._last_seen = now
        allowed = self._available(now) + _TOLERANCE >= cost
        retry_after = 0.0
        if allowed:
            self._consume(now, cost)
        else:
            retry_after = _round_up_wait(
                now,
                self._estimate_wait(now, cost),
                lambda when: self._available(when) + _TOLERANCE >= cost,
            )
        return Decision(now, cost, allowed, retry_after, max(0.0, self._available(now)))

    def _check(self, timestamp: object, cost: object, previous: float) -> tuple[float, float]:
        now = _finite(timestamp, "timestamp")
        amount = _positive(cost, "cost")
        if now < previous:
            raise ValueError(f"timestamps must be non-decreasing: {now} follows {previous}")
        if amount > self._max_cost:
            raise ValueError(f"cost {amount} exceeds the quota of {self._max_cost}")
        self._check_time(now)
        return now, amount

    def _check_time(self, now: float) -> None:
        """Reject timestamps the limiter cannot represent."""

    def _available(self, now: float) -> float:
        raise NotImplementedError

    def _consume(self, now: float, cost: float) -> None:
        raise NotImplementedError

    def _estimate_wait(self, now: float, cost: float) -> float:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket allowing bursts of ``capacity`` at ``refill_rate`` per second."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self.capacity = _positive(capacity, "capacity")
        self.refill_rate = _positive(refill_rate, "refill_rate")
        if not math.isfinite(self.capacity / self.refill_rate):
            raise ValueError("refill_rate is too small for capacity")
        super().__init__(self.capacity)
        # State changes only when tokens are spent, so denied requests cannot
        # accumulate rounding error.
        self._tokens = self.capacity
        self._updated_at: float | None = None

    def _available(self, now: float) -> float:
        if self._updated_at is None:
            return self._tokens
        refill = (now - self._updated_at) * self.refill_rate
        return min(self.capacity, self._tokens + refill)

    def _consume(self, now: float, cost: float) -> None:
        self._tokens = max(0.0, self._available(now) - cost)
        self._updated_at = now

    def _estimate_wait(self, now: float, cost: float) -> float:
        return (cost - self._available(now)) / self.refill_rate


class SlidingWindowCounter(_Limiter):
    """Sliding-window-counter limiter of ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive(limit, "limit")
        self.window_s = _positive(window_s, "window_s")
        if not math.isfinite(2 * self.window_s):
            raise ValueError("window_s is too large")
        super().__init__(self.limit)
        self._index = 0
        self._current = 0.0
        self._previous = 0.0

    def _check_time(self, now: float) -> None:
        if not math.isfinite(now / self.window_s):
            raise ValueError("timestamp is too large for window_s")

    def _counts(self, now: float) -> tuple[int, float, float]:
        """Return ``(window index, previous count, current count)`` at ``now``."""
        index = math.floor(now / self.window_s)
        if index == self._index:
            return index, self._previous, self._current
        if index == self._index + 1:
            return index, self._current, 0.0
        return index, 0.0, 0.0

    def _available(self, now: float) -> float:
        index, previous, current = self._counts(now)
        fraction = min(1.0, max(0.0, (now - index * self.window_s) / self.window_s))
        return self.limit - (previous * (1.0 - fraction) + current)

    def _consume(self, now: float, cost: float) -> None:
        self._index, self._previous, current = self._counts(now)
        self._current = current + cost

    def _estimate_wait(self, now: float, cost: float) -> float:
        index, previous, current = self._counts(now)
        room = self.limit - cost - current
        if room < 0:
            # Only the next window can admit it, where today's count decays.
            index, previous, room = index + 1, current, self.limit - cost
        fraction = max(0.0, 1.0 - room / previous) if previous > 0 else 0.0
        return (index + fraction) * self.window_s - now


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[float | tuple[float, float]],
) -> SimulationReport:
    """Replay ``trace`` through ``limiter`` and summarise the decisions.

    Each item is a timestamp (cost 1.0) or a ``(timestamp, cost)`` pair.  The
    whole trace is validated first, so an invalid one raises ``ValueError``
    without changing the limiter.
    """
    if isinstance(trace, (str, bytes)) or not isinstance(trace, Iterable):
        raise ValueError("trace must be an iterable of timestamps or (timestamp, cost) pairs")
    requests: list[tuple[float, float]] = []
    previous = limiter._last_seen
    for item in trace:
        if isinstance(item, (tuple, list)):
            if len(item) != 2:
                raise ValueError("trace pairs must be (timestamp, cost)")
            timestamp, cost = item
        else:
            timestamp, cost = item, 1.0
        previous, cost = limiter._check(timestamp, cost, previous)
        requests.append((previous, cost))

    decisions = tuple(limiter.allow(timestamp, cost) for timestamp, cost in requests)
    denied = [decision for decision in decisions if not decision.allowed]
    streak = longest = 0
    for decision in decisions:
        streak = 0 if decision.allowed else streak + 1
        longest = max(longest, streak)
    return SimulationReport(
        decisions=decisions,
        total=len(decisions),
        allowed=len(decisions) - len(denied),
        rejected=len(denied),
        rejection_rate=len(denied) / len(decisions) if decisions else 0.0,
        allowed_cost=math.fsum(d.cost for d in decisions if d.allowed),
        rejected_cost=math.fsum(d.cost for d in denied),
        max_retry_after_s=max((d.retry_after_s for d in denied), default=0.0),
        longest_rejection_streak=longest,
    )


def _round_up_wait(now: float, wait: float, admits: Callable[[float], bool]) -> float:
    """Nudge ``wait`` upwards until ``now + wait`` is admitted despite rounding."""
    wait = max(0.0, wait)
    bump = math.ulp(max(abs(now + wait), wait))
    while not admits(now + wait):
        wait += bump
        bump *= 2
    return wait


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result
