"""Sliding-window retry budgets with deterministic circuit-open transitions.

Variant d29a-097.  A :class:`RetryBudgetTracker` keeps, per service, a sliding
window of attempts.  Each attempt is either a first try or a retry.  The
retry ratio is ``retries / total`` over the window ``(now - window, now]``.
When the ratio exceeds the service's error budget (``max_retry_ratio``) and
the window holds at least ``min_requests`` attempts, the circuit opens.

Circuit states and transitions (all driven by timestamps, never by the wall
clock):

* ``CLOSED`` -> ``OPEN``: budget exceeded with enough traffic in the window.
* ``OPEN`` -> ``HALF_OPEN``: ``cooldown_seconds`` have elapsed since opening.
* ``HALF_OPEN`` -> ``CLOSED``: the probe attempt is a first try (not a retry);
  the window history is reset so old retries cannot reopen the circuit.
* ``HALF_OPEN`` -> ``OPEN``: the probe attempt is a retry; the circuit reopens
  at that probe's timestamp.

Timestamps are finite, non-negative numbers no larger than
:data:`MAX_TIMESTAMP`.  Attempts for a service must arrive in non-decreasing
timestamp order.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, Iterable, List, Optional, Tuple, Union

__all__ = [
    "MAX_TIMESTAMP",
    "Attempt",
    "CircuitSnapshot",
    "CircuitState",
    "RetryBudgetTracker",
    "ServiceBudget",
    "WindowStats",
    "window_stats",
]

MAX_TIMESTAMP = float(2**53)

Number = Union[int, float]


class CircuitState(str, Enum):
    """State of a service circuit."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_number(name: str, value: object, *, minimum: float, exclusive_min: bool = False) -> Number:
    """Validate a finite real number bounded by :data:`MAX_TIMESTAMP`.

    Integers are checked before any float conversion so that huge integers
    produce a ``ValueError`` rather than an ``OverflowError``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if abs(value) > MAX_TIMESTAMP:
        raise ValueError(f"{name} must be at most {MAX_TIMESTAMP:.0f} in magnitude")
    if value < minimum or (exclusive_min and value == minimum):
        bound = ">" if exclusive_min else ">="
        raise ValueError(f"{name} must be {bound} {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class ServiceBudget:
    """Error budget for one service.

    ``max_retry_ratio`` is a fraction in ``(0, 1]``.  ``window_seconds`` is the
    sliding window length (> 0).  ``min_requests`` (>= 1) is the number of
    attempts the window must hold before the budget can trip the circuit.
    ``cooldown_seconds`` (>= 0) is how long an open circuit waits before it
    allows a probe.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        _require_str("service", self.service)
        ratio = _require_number("max_retry_ratio", self.max_retry_ratio, minimum=0, exclusive_min=True)
        if ratio > 1:
            raise ValueError(f"max_retry_ratio must be <= 1, got {ratio}")
        _require_number("window_seconds", self.window_seconds, minimum=0, exclusive_min=True)
        _require_int("min_requests", self.min_requests, 1)
        _require_number("cooldown_seconds", self.cooldown_seconds, minimum=0)
        object.__setattr__(self, "max_retry_ratio", float(ratio))
        object.__setattr__(self, "window_seconds", float(self.window_seconds))
        object.__setattr__(self, "cooldown_seconds", float(self.cooldown_seconds))


@dataclass(frozen=True)
class Attempt:
    """One request attempt against ``service`` at ``timestamp``."""

    service: str
    timestamp: Number
    is_retry: bool

    def __post_init__(self) -> None:
        _require_str("service", self.service)
        _require_number("timestamp", self.timestamp, minimum=0)
        _require_bool("is_retry", self.is_retry)


@dataclass(frozen=True)
class WindowStats:
    """Attempt counts and retry ratio over one window."""

    total: int
    retries: int

    @property
    def ratio(self) -> float:
        """Retries divided by total attempts; ``0.0`` for an empty window."""
        if self.total == 0:
            return 0.0
        return self.retries / self.total


@dataclass(frozen=True)
class CircuitSnapshot:
    """Point-in-time view of one service circuit."""

    service: str
    state: CircuitState
    total: int
    retries: int
    ratio: float
    opened_at: Optional[Number]


def _validate_now(now: object) -> Number:
    return _require_number("now", now, minimum=0)


def _check_window(attempts: Iterable[object], now: Number, window_seconds: float) -> Tuple[int, int, str]:
    """Count attempts in ``(now - window_seconds, now]`` after validating all."""
    lower = now - window_seconds
    total = 0
    retries = 0
    service: Optional[str] = None
    for index, item in enumerate(attempts):
        if not isinstance(item, Attempt):
            raise TypeError(f"attempts[{index}] must be an Attempt, got {type(item).__name__}")
        if service is None:
            service = item.service
        elif item.service != service:
            raise ValueError(
                f"attempts mix services {service!r} and {item.service!r}; "
                "window_stats works on a single service"
            )
        if item.timestamp > now:
            raise ValueError(f"attempts[{index}] timestamp {item.timestamp} is after now {now}")
        if item.timestamp > lower:
            total += 1
            if item.is_retry:
                retries += 1
    return total, retries, service or ""


def window_stats(attempts: Iterable[Attempt], *, now: Number, window_seconds: Number) -> WindowStats:
    """Count attempts and retries in the window ``(now - window_seconds, now]``.

    Every record is validated, including those outside the window.  All
    attempts must belong to one service.  An empty iterable yields an empty
    window.
    """
    if not isinstance(attempts, Iterable):
        raise TypeError("attempts must be an iterable of Attempt")
    now_value = _validate_now(now)
    window = float(_require_number("window_seconds", window_seconds, minimum=0, exclusive_min=True))
    total, retries, _ = _check_window(attempts, now_value, window)
    return WindowStats(total=total, retries=retries)


@dataclass
class _ServiceState:
    budget: ServiceBudget
    events: Deque[Tuple[Number, bool]]
    state: CircuitState = CircuitState.CLOSED
    opened_at: Optional[Number] = None
    last_seen: Optional[Number] = None


class RetryBudgetTracker:
    """Track retry ratios per service and drive circuit transitions.

    ``record`` and ``snapshot`` take a ``now`` timestamp.  Timestamps for each
    service must be non-decreasing; a timestamp earlier than the last one seen
    for that service raises ``ValueError``.
    """

    def __init__(self, budgets: Iterable[ServiceBudget]) -> None:
        if not isinstance(budgets, Iterable):
            raise TypeError("budgets must be an iterable of ServiceBudget")
        self._services: Dict[str, _ServiceState] = {}
        for index, budget in enumerate(budgets):
            if not isinstance(budget, ServiceBudget):
                raise TypeError(f"budgets[{index}] must be a ServiceBudget, got {type(budget).__name__}")
            if budget.service in self._services:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._services[budget.service] = _ServiceState(budget=budget, events=deque())

    def _get(self, service: object) -> _ServiceState:
        name = _require_str("service", service)
        try:
            return self._services[name]
        except KeyError:
            raise ValueError(f"unknown service {name!r}") from None

    def _prune(self, st: _ServiceState, now: Number) -> None:
        lower = now - st.budget.window_seconds
        while st.events and st.events[0][0] <= lower:
            st.events.popleft()

    def _advance_clock(self, st: _ServiceState, now: Number) -> None:
        if st.last_seen is not None and now < st.last_seen:
            raise ValueError(f"timestamp {now} is before last seen {st.last_seen}")
        st.last_seen = now
        if st.state is CircuitState.OPEN and st.opened_at is not None:
            if now - st.opened_at >= st.budget.cooldown_seconds:
                st.state = CircuitState.HALF_OPEN
        self._prune(st, now)

    def _stats(self, st: _ServiceState) -> WindowStats:
        retries = sum(1 for _, is_retry in st.events if is_retry)
        return WindowStats(total=len(st.events), retries=retries)

    def _snapshot(self, name: str, st: _ServiceState) -> CircuitSnapshot:
        stats = self._stats(st)
        return CircuitSnapshot(
            service=name,
            state=st.state,
            total=stats.total,
            retries=stats.retries,
            ratio=stats.ratio,
            opened_at=st.opened_at,
        )

    def record(self, attempt: Attempt) -> CircuitSnapshot:
        """Record ``attempt`` and return the service snapshot after it."""
        if not isinstance(attempt, Attempt):
            raise TypeError(f"attempt must be an Attempt, got {type(attempt).__name__}")
        st = self._get(attempt.service)
        now = attempt.timestamp
        self._advance_clock(st, now)

        if st.state is CircuitState.HALF_OPEN:
            if attempt.is_retry:
                st.state = CircuitState.OPEN
                st.opened_at = now
            else:
                st.state = CircuitState.CLOSED
                st.opened_at = None
                st.events.clear()

        st.events.append((now, attempt.is_retry))
        self._prune(st, now)

        if st.state is CircuitState.CLOSED:
            stats = self._stats(st)
            if stats.total >= st.budget.min_requests and stats.ratio > st.budget.max_retry_ratio:
                st.state = CircuitState.OPEN
                st.opened_at = now
        return self._snapshot(attempt.service, st)

    def snapshot(self, service: str, now: Number) -> CircuitSnapshot:
        """Return the circuit view for ``service`` at ``now`` without recording."""
        st = self._get(service)
        now_value = _validate_now(now)
        self._advance_clock(st, now_value)
        return self._snapshot(service, st)

    def allow_retry(self, service: str, now: Number) -> bool:
        """Return whether a retry may be sent at ``now``.

        Retries are blocked while the circuit is ``OPEN``.  ``HALF_OPEN`` lets
        the probe through.
        """
        return self.snapshot(service, now).state is not CircuitState.OPEN

    def snapshots(self, now: Number) -> List[CircuitSnapshot]:
        """Return snapshots for every budgeted service, sorted by service name."""
        now_value = _validate_now(now)
        result: List[CircuitSnapshot] = []
        for name in sorted(self._services):
            st = self._services[name]
            self._advance_clock(st, now_value)
            result.append(self._snapshot(name, st))
        return result
