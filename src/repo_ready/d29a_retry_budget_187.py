"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  Each request outcome is a :class:`RetryRecord` with a
``service``, a ``at`` timestamp in seconds, and whether it was ``retried``.
An :class:`ErrorBudget` gives the largest tolerated retry ratio for a service.

:func:`evaluate_retry_budgets` counts the records that fall inside the sliding
window ``(now - window_seconds, now]`` and computes, per budgeted service,
``retries / requests``.  The circuit is ``open`` when at least
``min_requests`` requests were seen and the ratio is strictly greater than the
budget; otherwise it is ``closed``.  Records for services without a budget are
ignored.  Results are sorted by service name, so the output is deterministic.

Invalid input raises :class:`TypeError` for wrong types and :class:`ValueError`
for out-of-range or inconsistent values.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CIRCUIT_CLOSED",
    "CIRCUIT_OPEN",
    "CIRCUITS",
    "ErrorBudget",
    "RetryRecord",
    "ServiceRetryStatus",
    "evaluate_retry_budgets",
]

CIRCUIT_CLOSED = "closed"
CIRCUIT_OPEN = "open"

#: Circuit states, closed (healthy) first.
CIRCUITS = (CIRCUIT_CLOSED, CIRCUIT_OPEN)


def _check_service(value: object, field: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


def _check_real(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return float(value)


def _check_ratio(value: object, field: str) -> float:
    number = _check_real(value, field)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{field} must be between 0 and 1, got {value!r}")
    return number


@dataclass(frozen=True)
class ErrorBudget:
    """Largest tolerated retry ratio (retries / requests) for one service."""

    service: str
    max_retry_ratio: float

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        _check_ratio(self.max_retry_ratio, "max_retry_ratio")


@dataclass(frozen=True)
class RetryRecord:
    """One request outcome: the service, its timestamp and whether it retried."""

    service: str
    at: float
    retried: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        _check_real(self.at, "at")
        if not isinstance(self.retried, bool):
            raise TypeError(
                f"retried must be a bool, got {type(self.retried).__name__}"
            )


@dataclass(frozen=True)
class ServiceRetryStatus:
    """Window statistics and circuit state for one budgeted service."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    circuit: str


def evaluate_retry_budgets(
    records: Iterable[RetryRecord],
    budgets: Iterable[ErrorBudget],
    *,
    now: float,
    window_seconds: float = 60.0,
    min_requests: int = 1,
) -> list[ServiceRetryStatus]:
    """Return one :class:`ServiceRetryStatus` per budget, sorted by service.

    A record counts when ``now - window_seconds < at <= now``.  The circuit
    opens when ``requests >= min_requests`` and ``retry_ratio`` exceeds the
    budget.  A service with no requests in the window has a ratio of ``0.0``.
    """
    now_value = _check_real(now, "now")
    window = _check_real(window_seconds, "window_seconds")
    if window <= 0:
        raise ValueError(f"window_seconds must be positive, got {window_seconds!r}")
    if isinstance(min_requests, bool) or not isinstance(min_requests, int):
        raise TypeError(
            f"min_requests must be an int, got {type(min_requests).__name__}"
        )
    if min_requests < 1:
        raise ValueError(f"min_requests must be at least 1, got {min_requests!r}")

    budget_list = list(budgets)
    counts: dict[str, list[int]] = {}
    for budget in budget_list:
        if not isinstance(budget, ErrorBudget):
            raise TypeError(
                f"budgets must contain ErrorBudget, got {type(budget).__name__}"
            )
        if budget.service in counts:
            raise ValueError(f"duplicate error budget for service {budget.service!r}")
        counts[budget.service] = [0, 0]

    start = now_value - window
    for record in records:
        if not isinstance(record, RetryRecord):
            raise TypeError(
                f"records must contain RetryRecord, got {type(record).__name__}"
            )
        if record.service not in counts:
            continue
        if not start < float(record.at) <= now_value:
            continue
        tally = counts[record.service]
        tally[0] += 1
        if record.retried:
            tally[1] += 1

    statuses: list[ServiceRetryStatus] = []
    for budget in sorted(budget_list, key=lambda item: item.service):
        requests, retries = counts[budget.service]
        ratio = retries / requests if requests else 0.0
        is_open = requests >= min_requests and ratio > budget.max_retry_ratio
        statuses.append(
            ServiceRetryStatus(
                service=budget.service,
                requests=requests,
                retries=retries,
                retry_ratio=ratio,
                max_retry_ratio=budget.max_retry_ratio,
                circuit=CIRCUIT_OPEN if is_open else CIRCUIT_CLOSED,
            )
        )
    return statuses
