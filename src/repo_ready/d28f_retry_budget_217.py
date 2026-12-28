"""Retry budget (variant d28f-217): sliding-window retry ratios per service.

Each service has a :class:`ServiceBudget` that caps the share of requests
which may be retries.  Request events are counted in a sliding window of
``window_s`` seconds ending at the evaluation time; the window is half-open,
so an event at time ``t`` is inside the window ending at ``end`` when
``end - window_s < t <= end``.

The circuit for a service is open when the window holds at least
``min_requests`` events and the retry ratio strictly exceeds
``max_retry_ratio``.  A ratio exactly equal to the budget keeps the circuit
closed.

All results are deterministic: events are processed in ``(timestamp, input
position)`` order and reports are sorted by service name.  Validation errors
name the offending field but never echo its value.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

CircuitState = Literal["open", "closed"]


@dataclass(frozen=True)
class RetryEvent:
    """A single request to ``service`` at ``timestamp`` seconds."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        _check_finite(self.timestamp, "timestamp")
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")


@dataclass(frozen=True)
class ServiceBudget:
    """Error budget for one service."""

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        _check_finite(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 <= self.max_retry_ratio <= 1.0:
            raise ValueError("max_retry_ratio must be between 0 and 1")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an int")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")


@dataclass(frozen=True)
class BudgetStatus:
    """Window totals and circuit state for one service at one instant."""

    service: str
    total: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    circuit_open: bool


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state for ``service`` at ``timestamp``."""

    service: str
    timestamp: float
    state: CircuitState
    retry_ratio: float


def parse_event(record: Mapping[str, object]) -> RetryEvent:
    """Build a :class:`RetryEvent` from a mapping with ``service``,
    ``timestamp`` and ``is_retry`` keys.

    Raises ``TypeError`` when ``record`` is not a mapping or a field has the
    wrong type, and ``ValueError`` when a key is missing or a value is invalid.
    """
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    for key in ("service", "timestamp", "is_retry"):
        if key not in record:
            raise ValueError(f"record is missing {key!r}")
    return RetryEvent(
        service=record["service"],  # type: ignore[arg-type]
        timestamp=record["timestamp"],  # type: ignore[arg-type]
        is_retry=record["is_retry"],  # type: ignore[arg-type]
    )


def evaluate_budgets(
    events: Iterable[RetryEvent],
    budgets: Iterable[ServiceBudget],
    *,
    window_s: float,
    now: float,
) -> tuple[BudgetStatus, ...]:
    """Return the status of every budgeted service for the window ending at
    ``now``, sorted by service name.

    Services without events in the window report zero totals and a closed
    circuit.  Raises ``ValueError`` for duplicate budgets or events whose
    service has no budget.
    """
    window = _check_window(window_s)
    _check_finite(now, "now")
    budget_map = _budget_map(budgets)
    counts = {name: [0, 0] for name in budget_map}
    for event in _checked_events(events, budget_map):
        if now - window < event.timestamp <= now:
            counts[event.service][0] += 1
            counts[event.service][1] += event.is_retry
    return tuple(
        _status(budget_map[name], total, retries)
        for name, (total, retries) in sorted(counts.items())
    )


def circuit_transitions(
    events: Iterable[RetryEvent],
    budgets: Iterable[ServiceBudget],
    *,
    window_s: float,
) -> list[CircuitTransition]:
    """Replay ``events`` and return every circuit open/close transition.

    Every circuit starts closed.  After each event the window ending at that
    event's timestamp is re-evaluated for the event's service, and a
    transition is recorded whenever the circuit state changes.  Transitions
    are ordered by ``(timestamp, service)``.
    """
    window = _check_window(window_s)
    budget_map = _budget_map(budgets)
    ordered = sorted(
        enumerate(_checked_events(events, budget_map)),
        key=lambda item: (item[1].timestamp, item[0]),
    )
    windows: dict[str, deque[RetryEvent]] = {name: deque() for name in budget_map}
    retries = dict.fromkeys(budget_map, 0)
    is_open = dict.fromkeys(budget_map, False)
    transitions: list[CircuitTransition] = []
    for _, event in ordered:
        name = event.service
        queue = windows[name]
        queue.append(event)
        retries[name] += event.is_retry
        while queue[0].timestamp <= event.timestamp - window:
            retries[name] -= queue.popleft().is_retry
        status = _status(budget_map[name], len(queue), retries[name])
        if status.circuit_open != is_open[name]:
            is_open[name] = status.circuit_open
            transitions.append(
                CircuitTransition(
                    service=name,
                    timestamp=event.timestamp,
                    state="open" if status.circuit_open else "closed",
                    retry_ratio=status.retry_ratio,
                )
            )
    transitions.sort(key=lambda item: (item.timestamp, item.service))
    return transitions


def _status(budget: ServiceBudget, total: int, retries: int) -> BudgetStatus:
    ratio = retries / total if total else 0.0
    return BudgetStatus(
        service=budget.service,
        total=total,
        retries=retries,
        retry_ratio=ratio,
        max_retry_ratio=budget.max_retry_ratio,
        circuit_open=total >= budget.min_requests and ratio > budget.max_retry_ratio,
    )


def _budget_map(budgets: Iterable[ServiceBudget]) -> dict[str, ServiceBudget]:
    result: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise TypeError("budgets must contain ServiceBudget instances")
        if budget.service in result:
            raise ValueError("duplicate budget for a service")
        result[budget.service] = budget
    return result


def _checked_events(
    events: Iterable[RetryEvent], budget_map: Mapping[str, ServiceBudget]
) -> list[RetryEvent]:
    checked = list(events)
    for event in checked:
        if not isinstance(event, RetryEvent):
            raise TypeError("events must contain RetryEvent instances")
        if event.service not in budget_map:
            raise ValueError("event references a service without a budget")
    return checked


def _check_window(window_s: float) -> float:
    _check_finite(window_s, "window_s")
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    return float(window_s)


def _check_service(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    if not value.strip():
        raise ValueError(f"{name} must not be blank")


def _check_finite(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
