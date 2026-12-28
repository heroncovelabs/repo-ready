"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  Each attempt is a :class:`RetryRecord` (service,
timestamp in seconds, whether the attempt was a retry).  A
:class:`RetryBudget` gives a service its maximum tolerated retry ratio, the
length of the sliding window and the minimum number of requests needed before
the ratio is trusted.

The window at time ``t`` holds the records with ``t - window_seconds < timestamp
<= t``.  The circuit is **open** at ``t`` when the window holds at least
``min_requests`` records and ``retries / total > max_retry_ratio``; otherwise it
is **closed**.  The state only depends on the records and ``t``, so the result
is deterministic.

- :func:`circuit_transitions` replays a service's records and returns the
  instants at which the circuit flips (including window expiry).
- :func:`evaluate_retry_budgets` reports the state of every budget at ``now``.
- :func:`parse_retry_records` validates raw mappings into records.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CIRCUIT_CLOSED",
    "CIRCUIT_OPEN",
    "CIRCUIT_STATES",
    "BudgetStatus",
    "CircuitTransition",
    "RetryBudget",
    "RetryRecord",
    "circuit_transitions",
    "evaluate_retry_budgets",
    "parse_retry_records",
]

CIRCUIT_CLOSED = "closed"
CIRCUIT_OPEN = "open"

#: Circuit states, closed first.
CIRCUIT_STATES = (CIRCUIT_CLOSED, CIRCUIT_OPEN)


def _check_service(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("service must be a string")
    if not value.strip():
        raise ValueError("service must not be empty")
    return value


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(frozen=True)
class RetryRecord:
    """One attempt against ``service`` at ``timestamp`` seconds."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        if _check_number(self.timestamp, "timestamp") < 0:
            raise ValueError("timestamp must not be negative")
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")


@dataclass(frozen=True)
class RetryBudget:
    """Error budget for one service.

    ``max_retry_ratio`` is in ``[0, 1]``, ``window_seconds`` is positive and
    ``min_requests`` (at least 1) is the number of records needed before the
    circuit can open.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = _check_number(self.max_retry_ratio, "max_retry_ratio")
        if not 0 <= ratio <= 1:
            raise ValueError("max_retry_ratio must be between 0 and 1")
        window = _check_number(self.window_seconds, "window_seconds")
        if window <= 0:
            raise ValueError("window_seconds must be positive")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an int")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")


@dataclass(frozen=True)
class BudgetStatus:
    """State of one budget's window at the evaluated instant."""

    service: str
    total: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    circuit: str


@dataclass(frozen=True)
class CircuitTransition:
    """The circuit of ``service`` changed to ``state`` at ``timestamp``."""

    service: str
    timestamp: float
    state: str


def parse_retry_records(items: Iterable[Mapping[str, object]]) -> list[RetryRecord]:
    """Validate mappings with ``service``, ``timestamp`` and ``is_retry`` keys.

    Returns the records sorted by ``(timestamp, service, is_retry)``.
    """
    records: list[RetryRecord] = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        missing = [key for key in ("service", "timestamp", "is_retry") if key not in item]
        if missing:
            raise ValueError(f"record {index} is missing {', '.join(missing)}")
        records.append(
            RetryRecord(
                service=item["service"],  # type: ignore[arg-type]
                timestamp=item["timestamp"],  # type: ignore[arg-type]
                is_retry=item["is_retry"],  # type: ignore[arg-type]
            )
        )
    return _sorted_records(records)


def _sorted_records(records: Iterable[RetryRecord]) -> list[RetryRecord]:
    checked = list(records)
    for record in checked:
        if not isinstance(record, RetryRecord):
            raise TypeError("records must be RetryRecord instances")
    return sorted(checked, key=lambda r: (r.timestamp, r.service, r.is_retry))


def _window_counts(
    records: list[RetryRecord], now: float, window: float
) -> tuple[int, int]:
    total = 0
    retries = 0
    for record in records:
        if now - window < record.timestamp <= now:
            total += 1
            if record.is_retry:
                retries += 1
    return total, retries


def _circuit_state(total: int, retries: int, budget: RetryBudget) -> str:
    if total >= budget.min_requests and total > 0 and retries / total > budget.max_retry_ratio:
        return CIRCUIT_OPEN
    return CIRCUIT_CLOSED


def _budgets_by_service(budgets: Iterable[RetryBudget]) -> list[RetryBudget]:
    checked = list(budgets)
    seen: set[str] = set()
    for budget in checked:
        if not isinstance(budget, RetryBudget):
            raise TypeError("budgets must be RetryBudget instances")
        if budget.service in seen:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        seen.add(budget.service)
    return sorted(checked, key=lambda b: b.service)


def circuit_transitions(
    records: Iterable[RetryRecord], budget: RetryBudget
) -> list[CircuitTransition]:
    """Return the instants at which the circuit for ``budget.service`` changes.

    Only records for ``budget.service`` are used.  The circuit starts closed,
    so a transition is only reported when the state actually changes.  The
    candidate instants are each record's timestamp and the moment it leaves the
    window; ties are ordered by timestamp.
    """
    if not isinstance(budget, RetryBudget):
        raise TypeError("budget must be a RetryBudget")
    own = [r for r in _sorted_records(records) if r.service == budget.service]
    window = budget.window_seconds
    instants = sorted({r.timestamp for r in own} | {r.timestamp + window for r in own})

    transitions: list[CircuitTransition] = []
    state = CIRCUIT_CLOSED
    for now in instants:
        total, retries = _window_counts(own, now, window)
        new_state = _circuit_state(total, retries, budget)
        if new_state != state:
            transitions.append(CircuitTransition(budget.service, now, new_state))
            state = new_state
    return transitions


def evaluate_retry_budgets(
    records: Iterable[RetryRecord],
    budgets: Iterable[RetryBudget],
    now: float,
) -> list[BudgetStatus]:
    """Report every budget's window ending at ``now``, sorted by service.

    Records for services without a budget are ignored.  A service with a
    budget but no records in its window is reported as closed with zero
    counts.
    """
    _check_number(now, "now")
    if now < 0:
        raise ValueError("now must not be negative")
    checked = _sorted_records(records)
    statuses: list[BudgetStatus] = []
    for budget in _budgets_by_service(budgets):
        own = [r for r in checked if r.service == budget.service]
        total, retries = _window_counts(own, now, budget.window_seconds)
        ratio = retries / total if total else 0.0
        statuses.append(
            BudgetStatus(
                service=budget.service,
                total=total,
                retries=retries,
                retry_ratio=ratio,
                max_retry_ratio=budget.max_retry_ratio,
                circuit=_circuit_state(total, retries, budget),
            )
        )
    return statuses
