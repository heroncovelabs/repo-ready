"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library.  A :class:`RetryBudgetTracker` is built from
per-service :class:`ErrorBudget` objects.  Each request is reported as a
:class:`RequestRecord` (service, timestamp, whether it was a retry).  For a
service, the retry ratio is ``retries / requests`` over the requests whose
timestamp lies in the half-open window ``(now - window_seconds, now]``.

A circuit opens when the window holds at least ``min_requests`` requests and
its retry ratio is strictly greater than ``max_retry_ratio``.  It closes again
as soon as the ratio drops to or below the budget.  The state is a pure
function of the window contents at the evaluated time, so the same input
sequence always produces the same transitions.

Timestamps are shared by the whole tracker and must never move backwards:
every :meth:`RetryBudgetTracker.record` and :meth:`RetryBudgetTracker.snapshot`
call must use a time at or after the previous one.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "CIRCUIT_CLOSED",
    "CIRCUIT_OPEN",
    "STATES",
    "BudgetStatus",
    "ErrorBudget",
    "RequestRecord",
    "RetryBudgetTracker",
]

CIRCUIT_CLOSED = "closed"
CIRCUIT_OPEN = "open"

#: Circuit states, in declaration order.
STATES = (CIRCUIT_CLOSED, CIRCUIT_OPEN)


def _check_service(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"service must be a str, not {type(value).__name__}")
    if not value.strip():
        raise ValueError("service must be a non-empty string")
    return value


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float; reject bools, non-numbers and inf/nan."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is the allowed fraction of retries in ``[0, 1]``.
    ``window_seconds`` is the sliding window length and must be positive.
    ``min_requests`` is the number of windowed requests needed before the
    ratio can open the circuit.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = _check_real("max_retry_ratio", self.max_retry_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("max_retry_ratio must be within [0, 1]")
        window = _check_real("window_seconds", self.window_seconds)
        if window <= 0.0:
            raise ValueError("window_seconds must be greater than 0")
        minimum = _check_int("min_requests", self.min_requests)
        if minimum < 1:
            raise ValueError("min_requests must be at least 1")
        # Normalise numeric fields so equal budgets compare equal.
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)


@dataclass(frozen=True)
class RequestRecord:
    """One observed request: its service, timestamp and whether it was a retry."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        timestamp = _check_real("timestamp", self.timestamp)
        if not isinstance(self.is_retry, bool):
            raise TypeError(
                f"is_retry must be a bool, not {type(self.is_retry).__name__}"
            )
        object.__setattr__(self, "timestamp", timestamp)


@dataclass(frozen=True)
class BudgetStatus:
    """State of one service's budget at a given time.

    ``transitioned`` is true when ``state`` differs from ``previous_state``,
    the state reported by the previous status of the same service (initially
    closed).
    """

    service: str
    now: float
    requests: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    state: str
    previous_state: str

    @property
    def transitioned(self) -> bool:
        return self.state != self.previous_state

    @property
    def exhausted(self) -> bool:
        """True when the circuit is open."""
        return self.state == CIRCUIT_OPEN


@dataclass
class _ServiceState:
    budget: ErrorBudget
    events: deque = field(default_factory=deque)  # (timestamp, is_retry)
    retries: int = 0
    state: str = CIRCUIT_CLOSED


class RetryBudgetTracker:
    """Track sliding-window retry ratios for a fixed set of services."""

    def __init__(self, budgets: Iterable[ErrorBudget]) -> None:
        if isinstance(budgets, (str, bytes, Mapping)) or not isinstance(
            budgets, Iterable
        ):
            raise TypeError("budgets must be an iterable of ErrorBudget")
        self._services: dict[str, _ServiceState] = {}
        for budget in budgets:
            if not isinstance(budget, ErrorBudget):
                raise TypeError(
                    f"every budget must be an ErrorBudget, not {type(budget).__name__}"
                )
            if budget.service in self._services:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._services[budget.service] = _ServiceState(budget=budget)
        self._clock: float | None = None

    def _advance(self, now: float) -> None:
        if self._clock is not None and now < self._clock:
            raise ValueError(
                f"time must not move backwards: {now} < {self._clock}"
            )
        self._clock = now

    def _lookup(self, service: str) -> _ServiceState:
        _check_service(service)
        state = self._services.get(service)
        if state is None:
            raise ValueError(f"no budget configured for service {service!r}")
        return state

    def _evaluate(self, service: str, state: _ServiceState, now: float) -> BudgetStatus:
        cutoff = now - state.budget.window_seconds
        while state.events and state.events[0][0] <= cutoff:
            _, was_retry = state.events.popleft()
            if was_retry:
                state.retries -= 1
        requests = len(state.events)
        ratio = state.retries / requests if requests else 0.0
        previous = state.state
        if requests >= state.budget.min_requests and ratio > state.budget.max_retry_ratio:
            state.state = CIRCUIT_OPEN
        else:
            state.state = CIRCUIT_CLOSED
        return BudgetStatus(
            service=service,
            now=now,
            requests=requests,
            retries=state.retries,
            retry_ratio=ratio,
            max_retry_ratio=state.budget.max_retry_ratio,
            state=state.state,
            previous_state=previous,
        )

    def record(self, record: RequestRecord) -> BudgetStatus:
        """Add one request and return the service status at its timestamp."""
        if not isinstance(record, RequestRecord):
            raise TypeError(
                f"record must be a RequestRecord, not {type(record).__name__}"
            )
        state = self._lookup(record.service)
        self._advance(record.timestamp)
        state.events.append((record.timestamp, record.is_retry))
        if record.is_retry:
            state.retries += 1
        return self._evaluate(record.service, state, record.timestamp)

    def status(self, service: str, now: float) -> BudgetStatus:
        """Return the status of ``service`` at ``now`` without recording a request."""
        state = self._lookup(service)
        now_value = _check_real("now", now)
        self._advance(now_value)
        return self._evaluate(service, state, now_value)

    def snapshot(self, now: float) -> tuple[BudgetStatus, ...]:
        """Return the status of every service at ``now``, sorted by service name."""
        now_value = _check_real("now", now)
        self._advance(now_value)
        return tuple(
            self._evaluate(name, self._services[name], now_value)
            for name in sorted(self._services)
        )
