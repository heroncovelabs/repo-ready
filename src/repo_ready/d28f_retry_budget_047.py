"""Sliding-window retry budgets with deterministic circuit transitions (variant d28f-047).

Each service has an error budget: the maximum share of retries allowed among
the requests observed in a trailing time window. Records are replayed in a
deterministic order (timestamp, service, input position). A service's circuit
opens when its window holds at least ``min_requests`` requests and the retry
ratio exceeds the budget; an open circuit closes again once the ratio falls
back to or below the budget.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

CLOSED = "closed"
OPEN = "open"


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget for one service."""

    service: str
    max_retry_ratio: float
    window_s: int
    min_requests: int = 1

    def __post_init__(self) -> None:
        _require_name(self.service, "service")
        if isinstance(self.max_retry_ratio, bool) or not isinstance(self.max_retry_ratio, (int, float)):
            raise TypeError("max_retry_ratio must be a number")
        if math.isnan(self.max_retry_ratio) or not 0.0 <= self.max_retry_ratio <= 1.0:
            raise ValueError("max_retry_ratio must be between 0.0 and 1.0")
        if _require_int(self.window_s, "window_s") <= 0:
            raise ValueError("window_s must be positive")
        if _require_int(self.min_requests, "min_requests") < 1:
            raise ValueError("min_requests must be at least 1")


@dataclass(frozen=True)
class RequestRecord:
    """A single observed request; ``is_retry`` marks a retried attempt."""

    timestamp: int
    service: str
    is_retry: bool

    def __post_init__(self) -> None:
        if _require_int(self.timestamp, "timestamp") < 0:
            raise ValueError("timestamp must be non-negative")
        _require_name(self.service, "service")
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state for a service at a given timestamp."""

    timestamp: int
    service: str
    state: str
    retries: int
    total: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceStatus:
    """Final state of a service; the window is as of its last observed record."""

    service: str
    state: str
    retries: int
    total: int
    retry_ratio: float


@dataclass(frozen=True)
class RetryBudgetReport:
    transitions: tuple[CircuitTransition, ...]
    statuses: tuple[ServiceStatus, ...]


def parse_record(raw: Mapping[str, object]) -> RequestRecord:
    """Build a ``RequestRecord`` from a mapping, rejecting malformed input."""
    if not isinstance(raw, Mapping):
        raise TypeError("record must be a mapping")
    missing = [key for key in ("timestamp", "service", "is_retry") if key not in raw]
    if missing:
        raise ValueError(f"record is missing fields: {', '.join(missing)}")
    return RequestRecord(
        timestamp=raw["timestamp"],  # type: ignore[arg-type]
        service=raw["service"],  # type: ignore[arg-type]
        is_retry=raw["is_retry"],  # type: ignore[arg-type]
    )


def evaluate_retry_budgets(
    records: Iterable[RequestRecord | Mapping[str, object]],
    budgets: Iterable[ServiceBudget],
) -> RetryBudgetReport:
    """Replay records against per-service budgets and report circuit transitions.

    Records may be ``RequestRecord`` instances or mappings accepted by
    ``parse_record``. Every record must reference a budgeted service. Window
    membership is half-open: a request at time ``t`` stays in the window while
    the current time is below ``t + window_s``.
    """
    budget_by_service: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise TypeError("budgets must contain ServiceBudget instances")
        if budget.service in budget_by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        budget_by_service[budget.service] = budget

    parsed: list[tuple[int, RequestRecord]] = []
    for index, record in enumerate(records):
        if not isinstance(record, RequestRecord):
            record = parse_record(record)
        if record.service not in budget_by_service:
            raise ValueError(f"record {index} references unknown service {record.service!r}")
        parsed.append((index, record))
    parsed.sort(key=lambda item: (item[1].timestamp, item[1].service, item[0]))

    windows: dict[str, deque[RequestRecord]] = {name: deque() for name in budget_by_service}
    retries: dict[str, int] = dict.fromkeys(budget_by_service, 0)
    states: dict[str, str] = dict.fromkeys(budget_by_service, CLOSED)
    transitions: list[CircuitTransition] = []

    for _, record in parsed:
        name = record.service
        budget = budget_by_service[name]
        window = windows[name]
        while window and window[0].timestamp <= record.timestamp - budget.window_s:
            retries[name] -= window.popleft().is_retry
        window.append(record)
        retries[name] += record.is_retry

        total = len(window)
        ratio = retries[name] / total
        if states[name] == CLOSED:
            should_flip = total >= budget.min_requests and ratio > budget.max_retry_ratio
        else:
            should_flip = ratio <= budget.max_retry_ratio
        if should_flip:
            states[name] = OPEN if states[name] == CLOSED else CLOSED
            transitions.append(
                CircuitTransition(record.timestamp, name, states[name], retries[name], total, ratio)
            )

    statuses = tuple(
        ServiceStatus(
            service=name,
            state=states[name],
            retries=retries[name],
            total=len(windows[name]),
            retry_ratio=retries[name] / len(windows[name]) if windows[name] else 0.0,
        )
        for name in sorted(budget_by_service)
    )
    return RetryBudgetReport(transitions=tuple(transitions), statuses=statuses)


def _require_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int")
    return value


def _require_name(value: object, field: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str")
    if not value.strip():
        raise ValueError(f"{field} must be non-empty")
