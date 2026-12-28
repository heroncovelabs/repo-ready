"""Retry budget tracking (variant d28f-197).

Tracks the ratio of retried requests to all requests per service over a
sliding time window and compares it against a per-service error budget.  A
service's circuit opens as soon as its windowed retry ratio exceeds the
budget (once enough requests have been seen) and closes again once the ratio
is back within budget and the cooldown since opening has elapsed.

Events are replayed in a deterministic order: by timestamp, then service
name, then input position, so the same input always yields the same
transitions regardless of how the caller ordered it.  The window for an event
at time ``t`` covers the half-open interval ``(t - window_s, t]``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

CircuitState = Literal["closed", "open"]

CLOSED: CircuitState = "closed"
OPEN: CircuitState = "open"

_EVENT_FIELDS = frozenset({"service", "timestamp", "retry"})


@dataclass(frozen=True)
class RetryEvent:
    """One request to ``service`` at integer ``timestamp``; ``retry`` marks a retry."""

    service: str
    timestamp: int
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int(self.timestamp, "timestamp", minimum=0)
        if not isinstance(self.retry, bool):
            raise ValueError("retry must be a bool")


@dataclass(frozen=True)
class ServiceBudget:
    """Error budget for one service.

    ``max_retry_ratio`` is the highest tolerated retry ratio (inclusive),
    ``min_requests`` the number of windowed requests needed before the
    circuit may open, and ``cooldown_s`` the minimum time an open circuit
    stays open.
    """

    service: str
    max_retry_ratio: float
    min_requests: int = 1
    cooldown_s: int = 0

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError("max_retry_ratio must be a number")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError("max_retry_ratio must be within [0, 1]")
        _check_int(self.min_requests, "min_requests", minimum=1)
        _check_int(self.cooldown_s, "cooldown_s", minimum=0)


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change for ``service`` caused by the event at ``timestamp``."""

    service: str
    timestamp: int
    state: CircuitState
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceStatus:
    """Windowed counts and circuit state for one service as of its last event."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    state: CircuitState


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions in replay order and per-service statuses sorted by service."""

    transitions: tuple[CircuitTransition, ...]
    services: tuple[ServiceStatus, ...]


def parse_event(record: Mapping[str, object]) -> RetryEvent:
    """Build a :class:`RetryEvent` from a mapping with exactly the event fields."""
    if not isinstance(record, Mapping):
        raise ValueError("event record must be a mapping")
    keys = set(record)
    missing = _EVENT_FIELDS - keys
    if missing:
        raise ValueError(f"event record missing fields: {sorted(missing)}")
    unknown = keys - _EVENT_FIELDS
    if unknown:
        raise ValueError(f"event record has unknown fields: {sorted(map(str, unknown))}")
    return RetryEvent(
        service=record["service"],  # type: ignore[arg-type]
        timestamp=record["timestamp"],  # type: ignore[arg-type]
        retry=record["retry"],  # type: ignore[arg-type]
    )


def evaluate_retry_budget(
    events: Iterable[RetryEvent | Mapping[str, object]],
    budgets: Iterable[ServiceBudget],
    window_s: int,
) -> RetryBudgetReport:
    """Replay ``events`` against ``budgets`` over a ``window_s`` sliding window.

    Every event's service must have exactly one budget.  Budgeted services
    without events are reported as closed with zero requests.  Raises
    ``ValueError`` for malformed events, duplicate or missing budgets and a
    non-positive window.
    """
    _check_int(window_s, "window_s", minimum=1)
    budget_by_service: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise ValueError("budgets must be ServiceBudget instances")
        if budget.service in budget_by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        budget_by_service[budget.service] = budget

    parsed = [event if isinstance(event, RetryEvent) else parse_event(event) for event in events]
    for event in parsed:
        if event.service not in budget_by_service:
            raise ValueError(f"no budget for service {event.service!r}")
    order = sorted(range(len(parsed)), key=lambda i: (parsed[i].timestamp, parsed[i].service, i))

    windows: dict[str, deque[RetryEvent]] = {name: deque() for name in budget_by_service}
    retries: dict[str, int] = dict.fromkeys(budget_by_service, 0)
    states: dict[str, CircuitState] = dict.fromkeys(budget_by_service, CLOSED)
    opened_at: dict[str, int] = {}
    transitions: list[CircuitTransition] = []

    for index in order:
        event = parsed[index]
        name = event.service
        budget = budget_by_service[name]
        window = windows[name]
        window.append(event)
        retries[name] += event.retry
        while window[0].timestamp <= event.timestamp - window_s:
            retries[name] -= window.popleft().retry

        requests = len(window)
        ratio = retries[name] / requests
        over_budget = ratio > budget.max_retry_ratio
        if states[name] == CLOSED and over_budget and requests >= budget.min_requests:
            new_state: CircuitState = OPEN
            opened_at[name] = event.timestamp
        elif (
            states[name] == OPEN
            and not over_budget
            and event.timestamp - opened_at[name] >= budget.cooldown_s
        ):
            new_state = CLOSED
        else:
            continue
        states[name] = new_state
        transitions.append(
            CircuitTransition(name, event.timestamp, new_state, requests, retries[name], ratio)
        )

    services = tuple(
        ServiceStatus(
            service=name,
            requests=len(windows[name]),
            retries=retries[name],
            retry_ratio=retries[name] / len(windows[name]) if windows[name] else 0.0,
            state=states[name],
        )
        for name in sorted(budget_by_service)
    )
    return RetryBudgetReport(transitions=tuple(transitions), services=services)


def _check_service(service: object) -> None:
    if not isinstance(service, str) or not service.strip():
        raise ValueError("service must be a non-empty string")
    if service != service.strip():
        raise ValueError("service must not have surrounding whitespace")


def _check_int(value: object, name: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
