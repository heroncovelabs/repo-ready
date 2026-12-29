"""Sliding-window retry budgets with deterministic circuit-open transitions.

Variant d29a-237. Pure standard-library module with no I/O and no clock reads:
every evaluation takes an explicit ``now`` so results are reproducible.

Model
-----
- ``RequestRecord`` describes one observed request for one service: when it
  happened, whether it was a retry, and whether it failed.
- ``ErrorBudget`` gives the maximum tolerated retry ratio and error ratio for
  one service.
- ``BudgetConfig`` sets the sliding window length, the minimum number of
  requests before a budget can be breached, and the circuit cooldown.

``evaluate_window`` counts the records in the window ``(now - window_seconds,
now]`` for one service and reports the retry and error ratios. A ratio is
``count / requests`` and is ``0.0`` when the window holds no requests. A budget
is breached only once the window holds at least ``min_requests`` requests and
a ratio is strictly above its limit.

``evaluate_services`` does the same for many services at once and returns the
reports sorted by service name.

``next_circuit_state`` moves a ``CircuitStatus`` forward:

- a closed circuit opens at ``now`` when its window is breached;
- an open circuit stays open, with the same ``opened_at``, until ``cooldown_seconds``
  have passed since it opened;
- after the cooldown the circuit is re-evaluated from the current window: it
  opens again at ``now`` if still breached, otherwise it closes.

Errors: a wrong type raises ``TypeError``; a wrong value (empty string,
non-finite number, out of range, duplicate or unknown service, future
timestamp) raises ``RetryBudgetError``, which subclasses ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum


class RetryBudgetError(ValueError):
    """Raised when an input value is malformed or out of range."""


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"


@dataclass(frozen=True)
class RequestRecord:
    """One observed request for ``service`` at ``timestamp`` (seconds)."""

    service: str
    timestamp: float
    is_retry: bool
    is_error: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        object.__setattr__(self, "timestamp", _finite_float(self.timestamp, "timestamp"))
        _check_bool(self.is_retry, "is_retry")
        _check_bool(self.is_error, "is_error")


@dataclass(frozen=True)
class ErrorBudget:
    """Maximum tolerated ratios for one service, each in ``[0.0, 1.0]``."""

    service: str
    max_retry_ratio: float
    max_error_ratio: float

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        object.__setattr__(
            self,
            "max_retry_ratio",
            _ratio(self.max_retry_ratio, "max_retry_ratio"),
        )
        object.__setattr__(
            self,
            "max_error_ratio",
            _ratio(self.max_error_ratio, "max_error_ratio"),
        )


@dataclass(frozen=True)
class BudgetConfig:
    """Window and circuit settings shared by all services."""

    window_seconds: float
    min_requests: int = 1
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        window = _finite_float(self.window_seconds, "window_seconds")
        if window <= 0.0:
            raise RetryBudgetError("window_seconds must be greater than 0")
        object.__setattr__(self, "window_seconds", window)

        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an int")
        if self.min_requests < 1:
            raise RetryBudgetError("min_requests must be at least 1")

        cooldown = _finite_float(self.cooldown_seconds, "cooldown_seconds")
        if cooldown < 0.0:
            raise RetryBudgetError("cooldown_seconds must not be negative")
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class WindowReport:
    """Counts and ratios for one service over one window."""

    service: str
    window_start: float
    window_end: float
    requests: int
    retries: int
    errors: int
    retry_ratio: float
    error_ratio: float
    retry_breached: bool
    error_breached: bool

    @property
    def breached(self) -> bool:
        return self.retry_breached or self.error_breached


@dataclass(frozen=True)
class CircuitStatus:
    """Circuit state; ``opened_at`` is set only while the circuit is open."""

    state: CircuitState = CircuitState.CLOSED
    opened_at: float | None = field(default=None)

    def __post_init__(self) -> None:
        if not isinstance(self.state, CircuitState):
            raise TypeError("state must be a CircuitState")
        if self.state is CircuitState.OPEN:
            if self.opened_at is None:
                raise RetryBudgetError("an open circuit needs opened_at")
            object.__setattr__(
                self, "opened_at", _finite_float(self.opened_at, "opened_at")
            )
        elif self.opened_at is not None:
            raise RetryBudgetError("a closed circuit must not have opened_at")


def evaluate_window(
    records: Sequence[RequestRecord],
    budget: ErrorBudget,
    config: BudgetConfig,
    now: float,
) -> WindowReport:
    """Evaluate one service's sliding window ending at ``now``."""
    if not isinstance(budget, ErrorBudget):
        raise TypeError("budget must be an ErrorBudget")
    if not isinstance(config, BudgetConfig):
        raise TypeError("config must be a BudgetConfig")
    now_value = _finite_float(now, "now")
    checked = _check_records(records, now_value)

    window_start = now_value - config.window_seconds
    requests = retries = errors = 0
    for record in checked:
        if record.service != budget.service:
            raise RetryBudgetError(
                f"record for service {record.service!r} does not match budget "
                f"for {budget.service!r}"
            )
        if not window_start < record.timestamp <= now_value:
            continue
        requests += 1
        if record.is_retry:
            retries += 1
        if record.is_error:
            errors += 1

    retry_ratio = retries / requests if requests else 0.0
    error_ratio = errors / requests if requests else 0.0
    enough = requests >= config.min_requests
    return WindowReport(
        service=budget.service,
        window_start=window_start,
        window_end=now_value,
        requests=requests,
        retries=retries,
        errors=errors,
        retry_ratio=retry_ratio,
        error_ratio=error_ratio,
        retry_breached=enough and retry_ratio > budget.max_retry_ratio,
        error_breached=enough and error_ratio > budget.max_error_ratio,
    )


def evaluate_services(
    records: Sequence[RequestRecord],
    budgets: Sequence[ErrorBudget],
    config: BudgetConfig,
    now: float,
) -> tuple[WindowReport, ...]:
    """Evaluate every budgeted service; reports are sorted by service name.

    Every record must belong to a budgeted service, and each service may have
    only one budget.
    """
    if not isinstance(config, BudgetConfig):
        raise TypeError("config must be a BudgetConfig")
    if not isinstance(budgets, (list, tuple)):
        raise TypeError("budgets must be a list or tuple")
    now_value = _finite_float(now, "now")
    checked = _check_records(records, now_value)

    by_service: dict[str, ErrorBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ErrorBudget):
            raise TypeError("every budget must be an ErrorBudget")
        if budget.service in by_service:
            raise RetryBudgetError(f"duplicate budget for service {budget.service!r}")
        by_service[budget.service] = budget

    for record in checked:
        if record.service not in by_service:
            raise RetryBudgetError(f"no budget for service {record.service!r}")

    reports = []
    for service in sorted(by_service):
        service_records = [r for r in checked if r.service == service]
        reports.append(
            evaluate_window(service_records, by_service[service], config, now_value)
        )
    return tuple(reports)


def next_circuit_state(
    previous: CircuitStatus,
    report: WindowReport,
    config: BudgetConfig,
    now: float,
) -> CircuitStatus:
    """Return the circuit status at ``now`` given the latest window report."""
    if not isinstance(previous, CircuitStatus):
        raise TypeError("previous must be a CircuitStatus")
    if not isinstance(report, WindowReport):
        raise TypeError("report must be a WindowReport")
    if not isinstance(config, BudgetConfig):
        raise TypeError("config must be a BudgetConfig")
    now_value = _finite_float(now, "now")
    if now_value < report.window_end:
        raise RetryBudgetError("now must not be earlier than the report window end")

    if previous.state is CircuitState.OPEN:
        assert previous.opened_at is not None
        if now_value - previous.opened_at < config.cooldown_seconds:
            return previous

    if report.breached:
        return CircuitStatus(CircuitState.OPEN, now_value)
    return CircuitStatus(CircuitState.CLOSED, None)


def _check_service(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    if not value.strip():
        raise RetryBudgetError(f"{name} must not be empty")


def _check_bool(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise RetryBudgetError(f"{name} is out of range") from exc
    if not math.isfinite(result):
        raise RetryBudgetError(f"{name} must be finite")
    return result


def _ratio(value: object, name: str) -> float:
    result = _finite_float(value, name)
    if not 0.0 <= result <= 1.0:
        raise RetryBudgetError(f"{name} must be between 0.0 and 1.0")
    return result


def _check_records(records: object, now: float) -> tuple[RequestRecord, ...]:
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple")
    for record in records:
        if not isinstance(record, RequestRecord):
            raise TypeError("every record must be a RequestRecord")
        if record.timestamp > now:
            raise RetryBudgetError(
                f"record timestamp {record.timestamp} is later than now {now}"
            )
    return tuple(sorted(records, key=lambda r: (r.timestamp, r.service)))
