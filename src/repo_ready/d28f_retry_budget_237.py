"""Sliding-window retry budget tracking with circuit-open transitions (variant d28f-237).

Attempts are replayed in a deterministic order (timestamp, then service, then
input position). After each attempt, the service's window holds every attempt
with ``timestamp > current - window_s``. A service's circuit is *open* while
its window contains at least ``min_attempts`` attempts and either the retry
ratio or the error ratio strictly exceeds its budget; otherwise it is
*closed*. Every change of state is recorded as a :class:`Transition`.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping

CircuitState = Literal["closed", "open"]

STATE_CLOSED: CircuitState = "closed"
STATE_OPEN: CircuitState = "open"

_ATTEMPT_FIELDS = frozenset({"service", "timestamp", "is_retry", "failed"})


@dataclass(frozen=True)
class Attempt:
    """A single call to a service, either a first try or a retry."""

    service: str
    timestamp: float
    is_retry: bool
    failed: bool

    def __post_init__(self) -> None:
        _require_service(self.service, "attempt service")
        _require_number(self.timestamp, "attempt timestamp")
        if self.timestamp < 0:
            raise ValueError("attempt timestamp must be >= 0")
        _require_bool(self.is_retry, "attempt is_retry")
        _require_bool(self.failed, "attempt failed")


@dataclass(frozen=True)
class ErrorBudget:
    """Per-service limits on the retry and error ratios within the window."""

    service: str
    max_retry_ratio: float
    max_error_ratio: float
    min_attempts: int = 1

    def __post_init__(self) -> None:
        _require_service(self.service, "budget service")
        _require_ratio(self.max_retry_ratio, "max_retry_ratio")
        _require_ratio(self.max_error_ratio, "max_error_ratio")
        if isinstance(self.min_attempts, bool) or not isinstance(self.min_attempts, int):
            raise TypeError("min_attempts must be an int")
        if self.min_attempts < 1:
            raise ValueError("min_attempts must be >= 1")


@dataclass(frozen=True)
class Transition:
    """A change of circuit state caused by the attempt at ``timestamp``."""

    service: str
    timestamp: float
    state: CircuitState
    retry_ratio: float
    error_ratio: float


@dataclass(frozen=True)
class ServiceReport:
    """Window statistics for a service as of its most recent attempt."""

    service: str
    attempts: int
    retries: int
    failures: int
    retry_ratio: float
    error_ratio: float
    state: CircuitState


@dataclass(frozen=True)
class BudgetReport:
    """Per-service reports sorted by service name, plus ordered transitions."""

    services: tuple[ServiceReport, ...]
    transitions: tuple[Transition, ...]

    @property
    def open_services(self) -> tuple[str, ...]:
        return tuple(r.service for r in self.services if r.state == STATE_OPEN)


def parse_attempt(record: Mapping[str, Any]) -> Attempt:
    """Build an :class:`Attempt` from a mapping, rejecting malformed records."""
    if not isinstance(record, Mapping):
        raise TypeError("attempt record must be a mapping")
    missing = _ATTEMPT_FIELDS - record.keys()
    if missing:
        raise ValueError(f"attempt record missing fields: {', '.join(sorted(missing))}")
    unknown = record.keys() - _ATTEMPT_FIELDS
    if unknown:
        raise ValueError(f"attempt record has unknown fields: {', '.join(sorted(map(str, unknown)))}")
    return Attempt(
        service=record["service"],
        timestamp=record["timestamp"],
        is_retry=record["is_retry"],
        failed=record["failed"],
    )


def evaluate_retry_budget(
    attempts: Iterable[Attempt | Mapping[str, Any]],
    budgets: Iterable[ErrorBudget],
    window_s: float,
) -> BudgetReport:
    """Replay ``attempts`` against ``budgets`` over a sliding window of ``window_s`` seconds."""
    _require_number(window_s, "window_s")
    if window_s <= 0:
        raise ValueError("window_s must be > 0")

    budget_by_service: dict[str, ErrorBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ErrorBudget):
            raise TypeError("budgets must contain ErrorBudget instances")
        if budget.service in budget_by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        budget_by_service[budget.service] = budget

    parsed = [a if isinstance(a, Attempt) else parse_attempt(a) for a in attempts]
    for attempt in parsed:
        if attempt.service not in budget_by_service:
            raise ValueError(f"no budget defined for service {attempt.service!r}")
    ordered = sorted(enumerate(parsed), key=lambda item: (item[1].timestamp, item[1].service, item[0]))

    windows: dict[str, deque[Attempt]] = {name: deque() for name in budget_by_service}
    states: dict[str, CircuitState] = dict.fromkeys(budget_by_service, STATE_CLOSED)
    transitions: list[Transition] = []

    for _, attempt in ordered:
        window = windows[attempt.service]
        window.append(attempt)
        cutoff = attempt.timestamp - window_s
        while window[0].timestamp <= cutoff:
            window.popleft()

        budget = budget_by_service[attempt.service]
        retry_ratio, error_ratio = _ratios(window)
        breached = len(window) >= budget.min_attempts and (
            retry_ratio > budget.max_retry_ratio or error_ratio > budget.max_error_ratio
        )
        new_state = STATE_OPEN if breached else STATE_CLOSED
        if new_state != states[attempt.service]:
            states[attempt.service] = new_state
            transitions.append(
                Transition(attempt.service, attempt.timestamp, new_state, retry_ratio, error_ratio)
            )

    reports = []
    for name in sorted(budget_by_service):
        window = windows[name]
        retry_ratio, error_ratio = _ratios(window)
        reports.append(
            ServiceReport(
                service=name,
                attempts=len(window),
                retries=sum(a.is_retry for a in window),
                failures=sum(a.failed for a in window),
                retry_ratio=retry_ratio,
                error_ratio=error_ratio,
                state=states[name],
            )
        )
    return BudgetReport(services=tuple(reports), transitions=tuple(transitions))


def _ratios(window: deque[Attempt]) -> tuple[float, float]:
    if not window:
        return 0.0, 0.0
    total = len(window)
    retries = sum(a.is_retry for a in window)
    failures = sum(a.failed for a in window)
    return retries / total, failures / total


def _require_service(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str")
    if not value.strip():
        raise ValueError(f"{label} must be non-empty")


def _require_bool(value: object, label: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be a bool")


def _require_number(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")


def _require_ratio(value: object, label: str) -> None:
    _require_number(value, label)
    if not 0 <= value <= 1:
        raise ValueError(f"{label} must be within [0, 1]")
