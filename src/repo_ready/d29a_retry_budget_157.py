"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each :class:`RetryRecord` is one request attempt made against a service, and
flags whether that attempt was a retry.  A :class:`RetryBudget` allows at most
``max_retry_ratio`` retries among the attempts that fall inside a trailing
window of ``window_seconds`` ending at ``now``.

:func:`evaluate_budget` counts the attempts in ``(now - window_seconds, now]``
for one service.  The circuit is :attr:`CircuitState.OPEN` when there are at
least ``min_requests`` attempts and the retry ratio is strictly greater than
``max_retry_ratio``; otherwise it is :attr:`CircuitState.CLOSED`.  The result
depends only on the inputs, so identical inputs always give identical output.

Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Iterable

__all__ = [
    "BudgetStatus",
    "CircuitState",
    "RetryBudget",
    "RetryRecord",
    "evaluate_budget",
    "evaluate_budgets",
]


class CircuitState(Enum):
    """Circuit state of a service under its retry budget."""

    CLOSED = "closed"
    OPEN = "open"


def _check_real(value: object, name: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}")
    return number


def _check_service(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"service must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("service must be a non-empty string")
    return value


@dataclass(frozen=True)
class RetryRecord:
    """One request attempt against ``service`` at ``timestamp`` seconds."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        object.__setattr__(self, "timestamp", _check_real(self.timestamp, "timestamp"))
        if not isinstance(self.is_retry, bool):
            raise TypeError(f"is_retry must be a bool, got {type(self.is_retry).__name__}")


@dataclass(frozen=True)
class RetryBudget:
    """Retry allowance for ``service`` over a trailing ``window_seconds`` window.

    ``max_retry_ratio`` is the largest allowed share of retries among attempts
    (``0.0`` to ``1.0`` inclusive).  ``min_requests`` is the number of attempts
    needed before the budget can open the circuit, so that a single early
    retry does not trip it.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = _check_real(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        object.__setattr__(self, "max_retry_ratio", ratio)
        window = _check_real(self.window_seconds, "window_seconds")
        if window <= 0.0:
            raise ValueError(f"window_seconds must be positive, got {window!r}")
        object.__setattr__(self, "window_seconds", window)
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError(
                f"min_requests must be an int, got {type(self.min_requests).__name__}"
            )
        if self.min_requests < 1:
            raise ValueError(f"min_requests must be at least 1, got {self.min_requests!r}")


@dataclass(frozen=True)
class BudgetStatus:
    """Outcome of evaluating one :class:`RetryBudget` at a point in time."""

    service: str
    total: int
    retries: int
    retry_ratio: float
    circuit: CircuitState


def evaluate_budget(
    records: Iterable[RetryRecord], budget: RetryBudget, now: float
) -> BudgetStatus:
    """Evaluate ``budget`` against the attempts for its service at time ``now``.

    Only records for ``budget.service`` with timestamps in
    ``(now - window_seconds, now]`` are counted.  Records outside that range
    are ignored.  A window with no attempts has ratio ``0.0`` and a closed
    circuit.
    """
    if not isinstance(budget, RetryBudget):
        raise TypeError(f"budget must be a RetryBudget, got {type(budget).__name__}")
    current = _check_real(now, "now")
    start = current - budget.window_seconds

    total = 0
    retries = 0
    for record in records:
        if not isinstance(record, RetryRecord):
            raise TypeError(f"records must be RetryRecord, got {type(record).__name__}")
        if record.service != budget.service:
            continue
        if not start < record.timestamp <= current:
            continue
        total += 1
        if record.is_retry:
            retries += 1

    ratio = retries / total if total else 0.0
    is_open = total >= budget.min_requests and ratio > budget.max_retry_ratio
    return BudgetStatus(
        service=budget.service,
        total=total,
        retries=retries,
        retry_ratio=ratio,
        circuit=CircuitState.OPEN if is_open else CircuitState.CLOSED,
    )


def evaluate_budgets(
    records: Iterable[RetryRecord], budgets: Iterable[RetryBudget], now: float
) -> tuple[BudgetStatus, ...]:
    """Evaluate several budgets against the same records, sorted by service.

    Each service may appear at most once in ``budgets``; a duplicate raises
    :class:`ValueError`.  An empty ``budgets`` gives an empty tuple.
    """
    records_list = list(records)
    budgets_list = list(budgets)
    seen: set[str] = set()
    for budget in budgets_list:
        if not isinstance(budget, RetryBudget):
            raise TypeError(f"budgets must be RetryBudget, got {type(budget).__name__}")
        if budget.service in seen:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        seen.add(budget.service)
    statuses = [evaluate_budget(records_list, budget, now) for budget in budgets_list]
    return tuple(sorted(statuses, key=lambda status: status.service))
