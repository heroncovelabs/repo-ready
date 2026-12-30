"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each service has an :class:`ErrorBudget` that caps the ratio of retries to
requests observed inside a sliding time window.  A :class:`RequestRecord`
reports one request together with the number of retries it needed.  When the
window holds at least ``min_requests`` requests and its retry ratio exceeds
the budget, the service circuit is ``OPEN``; otherwise it is ``CLOSED``.

Everything is deterministic: time is always supplied explicitly as a number
(no wall clock), the window is the half-open interval
``(now - window_seconds, now]``, and results never depend on the order in
which budgets are configured.  :class:`RetryBudgetTracker` keeps a global
non-decreasing clock and records a :class:`CircuitTransition` whenever a
service circuit changes state.

Validation is strict: wrong types (including ``bool`` where a number is
expected), non-finite numbers, out-of-range values and malformed records raise
``TypeError`` or ``ValueError`` before any state is touched.  Error messages
name the offending field but never echo its value.

Standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CLOSED",
    "OPEN",
    "BudgetStatus",
    "CircuitTransition",
    "ErrorBudget",
    "RequestRecord",
    "RetryBudgetTracker",
    "evaluate_window",
]

CLOSED = "closed"
OPEN = "open"


def _real(value: object, name: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _int(value: object, name: str, minimum: int) -> int:
    """Return ``value`` as an int that is at least ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _service(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("service must be a string")
    if not value.strip():
        raise ValueError("service must be a non-empty string")
    return value


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is the largest allowed retries-per-request ratio, in
    ``[0, 1]``.  ``window_seconds`` is the sliding window length (> 0).
    ``min_requests`` is the number of requests a window must hold before the
    budget can open the circuit.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _service(self.service)
        ratio = _real(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("max_retry_ratio must be within [0, 1]")
        window = _real(self.window_seconds, "window_seconds")
        if window <= 0.0:
            raise ValueError("window_seconds must be > 0")
        _int(self.min_requests, "min_requests", 1)
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)


@dataclass(frozen=True)
class RequestRecord:
    """One request to ``service`` at ``timestamp`` that needed ``retries`` retries."""

    service: str
    timestamp: float
    retries: int = 0

    def __post_init__(self) -> None:
        _service(self.service)
        object.__setattr__(self, "timestamp", _real(self.timestamp, "timestamp"))
        _int(self.retries, "retries", 0)


@dataclass(frozen=True)
class BudgetStatus:
    """Evaluation of one service's budget at time ``now``."""

    service: str
    state: str
    requests: int
    retries: int
    retry_ratio: float
    window_start: float
    now: float


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change for ``service`` observed at time ``at``."""

    service: str
    previous: str
    current: str
    at: float


def _check_now(value: object, floor: float | None) -> float:
    now = _real(value, "now")
    if floor is not None and now < floor:
        raise ValueError("now must not be earlier than the tracker clock")
    return now


def _evaluate(budget: ErrorBudget, records: Iterable[RequestRecord], now: float) -> BudgetStatus:
    window_start = now - budget.window_seconds
    requests = 0
    retries = 0
    for record in records:
        if record.timestamp > now:
            raise ValueError("record timestamp is later than now")
        if record.service != budget.service or not window_start < record.timestamp:
            continue
        requests += 1
        retries += record.retries
    ratio = retries / requests if requests else 0.0
    is_open = requests >= budget.min_requests and ratio > budget.max_retry_ratio
    return BudgetStatus(
        service=budget.service,
        state=OPEN if is_open else CLOSED,
        requests=requests,
        retries=retries,
        retry_ratio=ratio,
        window_start=window_start,
        now=now,
    )


def evaluate_window(
    budget: ErrorBudget, records: Iterable[RequestRecord], now: object
) -> BudgetStatus:
    """Evaluate ``budget`` over ``records`` as of ``now`` without any state.

    Only records for ``budget.service`` inside ``(now - window_seconds, now]``
    count toward the ratio, but every record is type-checked and none may lie
    after ``now``.
    """
    if not isinstance(budget, ErrorBudget):
        raise TypeError("budget must be an ErrorBudget")
    items = _records_tuple(records)
    return _evaluate(budget, items, _check_now(now, None))


def _records_tuple(records: object) -> tuple[RequestRecord, ...]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of RequestRecord")
    items = tuple(records)
    for item in items:
        if not isinstance(item, RequestRecord):
            raise TypeError("records must contain only RequestRecord items")
    return items


@dataclass
class _ServiceState:
    budget: ErrorBudget
    records: list[RequestRecord] = field(default_factory=list)
    state: str = CLOSED


class RetryBudgetTracker:
    """Stateful tracker of retry budgets for several services.

    Records and status queries must arrive with non-decreasing times: the
    tracker clock never moves backwards.  Circuit transitions are appended to
    :attr:`transitions` in the order they happen.
    """

    def __init__(self, budgets: Iterable[ErrorBudget]) -> None:
        if isinstance(budgets, (str, bytes)) or not isinstance(budgets, Iterable):
            raise TypeError("budgets must be an iterable of ErrorBudget")
        self._services: dict[str, _ServiceState] = {}
        for budget in budgets:
            if not isinstance(budget, ErrorBudget):
                raise TypeError("budgets must contain only ErrorBudget items")
            if budget.service in self._services:
                raise ValueError("duplicate budget for service")
            self._services[budget.service] = _ServiceState(budget)
        self._clock: float | None = None
        self._transitions: list[CircuitTransition] = []

    @property
    def transitions(self) -> tuple[CircuitTransition, ...]:
        """All circuit transitions so far, in occurrence order."""
        return tuple(self._transitions)

    def services(self) -> tuple[str, ...]:
        """Configured service names in sorted order."""
        return tuple(sorted(self._services))

    def state(self, service: str) -> str:
        """Last recorded circuit state for ``service``."""
        return self._lookup(service).state

    def record(self, record: RequestRecord) -> BudgetStatus:
        """Add one request and return the service status at its timestamp."""
        if not isinstance(record, RequestRecord):
            raise TypeError("record must be a RequestRecord")
        entry = self._lookup(record.service)
        now = _check_now(record.timestamp, self._clock)
        entry.records.append(record)
        return self._advance(entry, now)

    def status(self, service: str, now: object) -> BudgetStatus:
        """Evaluate ``service`` at ``now``, recording any transition it causes."""
        entry = self._lookup(service)
        return self._advance(entry, _check_now(now, self._clock))

    def snapshot(self, now: object) -> tuple[BudgetStatus, ...]:
        """Evaluate every service at ``now``, sorted by service name."""
        checked = _check_now(now, self._clock)
        return tuple(self._advance(self._services[name], checked) for name in self.services())

    def _lookup(self, service: object) -> _ServiceState:
        name = _service(service)
        if name not in self._services:
            raise KeyError("no budget configured for service")
        return self._services[name]

    def _advance(self, entry: _ServiceState, now: float) -> BudgetStatus:
        self._clock = now
        window_start = now - entry.budget.window_seconds
        entry.records = [r for r in entry.records if window_start < r.timestamp <= now]
        status = _evaluate(entry.budget, entry.records, now)
        if status.state != entry.state:
            self._transitions.append(
                CircuitTransition(
                    service=entry.budget.service,
                    previous=entry.state,
                    current=status.state,
                    at=now,
                )
            )
            entry.state = status.state
        return status
