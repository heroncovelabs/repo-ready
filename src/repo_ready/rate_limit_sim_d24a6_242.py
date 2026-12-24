"""Deterministic rate-limit simulators for API quotas.

Two limiters are driven purely by caller-supplied timestamps in seconds; the
wall clock is never read:

* :class:`TokenBucket` holds up to ``capacity`` tokens, starts full and refills
  continuously at ``refill_rate`` tokens per second.
* :class:`SlidingWindowCounter` allows ``limit`` units per ``window_s`` seconds,
  estimating the sliding window as the current fixed window's count plus the
  previous window's count weighted by how much of it still overlaps.  Windows
  are aligned to multiples of ``window_s`` from timestamp 0.

:func:`simulate` replays a request trace through either limiter and returns a
:class:`SimulationReport`.  Rejected requests consume no quota.

Each number is read as its shortest decimal form (``0.1`` means exactly one
tenth) and the arithmetic is exact, so refills do not drift and need no
tolerance.  A request retried at ``timestamp + retry_after_s`` is allowed if no
other request is allowed in between.

Invalid parameters, costs and timestamps, including timestamps that go
backwards, raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Request:
    """One API request at ``timestamp`` seconds consuming ``cost`` quota units."""

    timestamp: float
    cost: float = 1


@dataclass(frozen=True)
class Decision:
    """The outcome of one request.

    ``remaining`` is the quota left right after the decision: fractional tokens
    for a token bucket, whole units for a sliding window.  ``retry_after_s`` is
    0.0 for allowed requests.
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    allowed_cost: float
    rejected_cost: float
    max_retry_after_s: float

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["decisions"] = list(data["decisions"])
        return data


class _Limiter:
    """Shared validation; subclasses implement ``_check_cost`` and ``_decide``."""

    def __init__(self) -> None:
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1) -> Decision:
        """Decide one request; timestamps must never decrease between calls."""
        now = self._check_timestamp(timestamp, self._last)
        units = self._check_cost(cost)
        self._last = now
        return self._decide(now, units)

    @staticmethod
    def _check_timestamp(timestamp: float, last: float | None) -> float:
        now = _finite(timestamp, "timestamp")
        if last is not None and now < last:
            raise ValueError(f"timestamps must not decrease: {now} after {last}")
        return now

    def _check_cost(self, cost: float) -> float:
        raise NotImplementedError

    def _decide(self, now: float, cost: float) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket: bursts up to ``capacity``, sustained ``refill_rate``/s."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        super().__init__()
        self.capacity = _positive(capacity, "capacity")
        self.refill_rate = _positive(refill_rate, "refill_rate")
        self._tokens = _exact(self.capacity)
        self._updated: Fraction | None = None

    def _check_cost(self, cost: float) -> float:
        units = _positive(cost, "cost")
        if units > self.capacity:
            raise ValueError(f"cost {units} exceeds capacity {self.capacity}")
        return units

    def _decide(self, now: float, cost: float) -> Decision:
        exact_now = _exact(now)
        rate = _exact(self.refill_rate)
        if self._updated is not None:
            refill = (exact_now - self._updated) * rate
            self._tokens = min(_exact(self.capacity), self._tokens + refill)
        self._updated = exact_now
        need = _exact(cost)
        allowed = self._tokens >= need
        retry_after = 0.0
        if allowed:
            self._tokens -= need
        else:
            retry_after = _retry_after(now, exact_now + (need - self._tokens) / rate)
        return Decision(now, cost, allowed, retry_after, float(self._tokens))


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter: about ``limit`` units in any ``window_s`` span."""

    def __init__(self, limit: int, window_s: float) -> None:
        super().__init__()
        self.limit = _positive_int(limit, "limit")
        self.window_s = _positive(window_s, "window_s")
        self._index: int | None = None
        self._current = 0
        self._previous = 0

    def _check_cost(self, cost: float) -> int:
        units = _positive_int(cost, "cost")
        if units > self.limit:
            raise ValueError(f"cost {units} exceeds limit {self.limit}")
        return units

    def _decide(self, now: float, cost: int) -> Decision:
        exact_now = _exact(now)
        window = _exact(self.window_s)
        index = math.floor(exact_now / window)
        if index != self._index:
            adjacent = self._index is not None and index == self._index + 1
            self._previous = self._current if adjacent else 0
            self._current = 0
            self._index = index
        start = index * window
        used = self._previous * (1 - (exact_now - start) / window) + self._current
        allowed = used + cost <= self.limit
        retry_after = 0.0
        if allowed:
            self._current += cost
            used += cost
        else:
            # Find the window in which the request first fits, then wait until
            # enough of the preceding window's count has slid out of it.
            spare = self.limit - self._current - cost
            if spare >= 0:
                weighted = self._previous
            else:
                start += window
                weighted = self._current
                spare = self.limit - cost
            ready = start + window * (1 - Fraction(spare, weighted))
            retry_after = _retry_after(now, ready)
        return Decision(now, cost, allowed, retry_after, math.floor(self.limit - used))


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[float | tuple[float, float] | Request],
) -> SimulationReport:
    """Replay ``trace`` through ``limiter`` and report every decision.

    Each item is a timestamp (cost 1), a ``(timestamp, cost)`` pair or a
    :class:`Request`.  The limiter keeps its state afterwards, so pass a new one
    for an independent run.  The whole trace is validated first: a
    ``ValueError`` leaves the limiter untouched.
    """
    if not isinstance(limiter, _Limiter):
        raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    requests: list[Request] = []
    last = limiter._last
    for item in trace:
        request = _as_request(item)
        last = limiter._check_timestamp(request.timestamp, last)
        limiter._check_cost(request.cost)
        requests.append(request)

    decisions = tuple(limiter.request(r.timestamp, r.cost) for r in requests)
    denied = [d for d in decisions if not d.allowed]
    return SimulationReport(
        decisions=decisions,
        total=len(decisions),
        allowed=len(decisions) - len(denied),
        rejected=len(denied),
        rejection_rate=len(denied) / len(decisions) if decisions else 0.0,
        allowed_cost=float(sum(_exact(d.cost) for d in decisions if d.allowed)),
        rejected_cost=float(sum(_exact(d.cost) for d in denied)),
        max_retry_after_s=max((d.retry_after_s for d in denied), default=0.0),
    )


def _as_request(item: object) -> Request:
    if isinstance(item, Request):
        return item
    if isinstance(item, (tuple, list)):
        if len(item) != 2:
            raise ValueError("trace pairs must be (timestamp, cost)")
        return Request(item[0], item[1])
    return Request(item)


def _retry_after(now: float, ready: Fraction) -> float:
    """Smallest practical float delay whose ``now + delay`` reaches ``ready``."""
    try:
        target = float(ready)
    except OverflowError:
        return math.inf
    while math.isfinite(target) and _exact(target) < ready:
        target = math.nextafter(target, math.inf)
    delay = target - now
    while now + delay < target:
        delay = math.nextafter(delay, math.inf)
    return delay


def _exact(value: float) -> Fraction:
    return Fraction(repr(value))


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)
