"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  :func:`evaluate_retry_budgets` replays request
events (:class:`RetryEvent`, or mappings parsed by :func:`parse_events`)
against one :class:`RetryBudget` per service:

- each event is one request attempt for a ``service`` at a ``timestamp``
  (seconds), flagged ``retry`` when it re-sends an earlier request;
- the window at time ``t`` holds the events with ``t - window_s < timestamp
  <= t``;
- the retry ratio is ``retries / requests`` within the window;
- a circuit is ``open`` when the window holds at least ``min_requests``
  requests and the ratio exceeds ``max_retry_ratio``, otherwise ``closed``.

Every circuit starts closed.  Windows are re-evaluated for every service at
each distinct event timestamp, after all events sharing that timestamp are
added, so the result does not depend on the input order of events.  A
:class:`CircuitTransition` is recorded whenever a circuit changes state;
transitions are ordered by timestamp, then service.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CLOSED",
    "OPEN",
    "CircuitTransition",
    "RetryBudget",
    "RetryBudgetReport",
    "RetryEvent",
    "ServiceWindow",
    "evaluate_retry_budgets",
    "parse_events",
]

CLOSED = "closed"
OPEN = "open"


def _check_service(service: object) -> str:
    if not isinstance(service, str) or not service.strip():
        raise ValueError("service must be a non-empty string")
    return service


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


@dataclass(frozen=True)
class RetryEvent:
    """One request attempt; ``retry`` marks a re-sent request."""

    service: str
    timestamp: float
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        if _check_number("timestamp", self.timestamp) < 0:
            raise ValueError("timestamp must be non-negative")
        if not isinstance(self.retry, bool):
            raise ValueError("retry must be a bool")


@dataclass(frozen=True)
class RetryBudget:
    """The highest tolerated retry ratio for one service."""

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = _check_number("max_retry_ratio", self.max_retry_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("max_retry_ratio must be between 0 and 1")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise ValueError("min_requests must be an integer")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit changing ``state`` at ``timestamp``, with its window stats."""

    service: str
    timestamp: float
    state: str
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceWindow:
    """The window and circuit state of one service at the last timestamp."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    state: str


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions in replay order and final windows ordered by service."""

    transitions: tuple[CircuitTransition, ...]
    services: tuple[ServiceWindow, ...]


def parse_events(records: Iterable[Mapping[str, object]]) -> list[RetryEvent]:
    """Build events from mappings with ``service``, ``timestamp`` and ``retry``.

    Raises :class:`ValueError` naming the index of the first malformed record.
    """
    events = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index}: must be a mapping")
        missing = [key for key in ("service", "timestamp", "retry") if key not in record]
        if missing:
            raise ValueError(f"record {index}: missing {', '.join(missing)}")
        try:
            events.append(
                RetryEvent(
                    service=record["service"],  # type: ignore[arg-type]
                    timestamp=record["timestamp"],  # type: ignore[arg-type]
                    retry=record["retry"],  # type: ignore[arg-type]
                )
            )
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from None
    return events


def _index_budgets(budgets: Iterable[RetryBudget]) -> dict[str, RetryBudget]:
    indexed: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise ValueError("budgets must be RetryBudget instances")
        if budget.service in indexed:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        indexed[budget.service] = budget
    return indexed


def evaluate_retry_budgets(
    events: Iterable[RetryEvent],
    budgets: Iterable[RetryBudget],
    *,
    window_s: float,
) -> RetryBudgetReport:
    """Replay ``events`` and report circuit transitions and final windows.

    Every event's service needs a budget; budgeted services without events
    stay closed with an empty window.
    """
    if _check_number("window_s", window_s) <= 0:
        raise ValueError("window_s must be positive")
    indexed = _index_budgets(budgets)
    ordered = list(events)
    for event in ordered:
        if not isinstance(event, RetryEvent):
            raise ValueError("events must be RetryEvent instances")
        if event.service not in indexed:
            raise ValueError(f"no budget for service {event.service!r}")
    ordered.sort(key=lambda event: event.timestamp)

    services = sorted(indexed)
    windows: dict[str, deque[RetryEvent]] = {service: deque() for service in services}
    retries = dict.fromkeys(services, 0)
    states = dict.fromkeys(services, CLOSED)
    transitions: list[CircuitTransition] = []

    position = 0
    while position < len(ordered):
        now = ordered[position].timestamp
        while position < len(ordered) and ordered[position].timestamp == now:
            event = ordered[position]
            windows[event.service].append(event)
            retries[event.service] += event.retry
            position += 1
        for service in services:
            window = windows[service]
            while window and window[0].timestamp <= now - window_s:
                retries[service] -= window.popleft().retry
            state = _circuit_state(len(window), retries[service], indexed[service])
            if state != states[service]:
                states[service] = state
                transitions.append(
                    CircuitTransition(
                        service=service,
                        timestamp=now,
                        state=state,
                        requests=len(window),
                        retries=retries[service],
                        retry_ratio=_ratio(retries[service], len(window)),
                    )
                )

    final = tuple(
        ServiceWindow(
            service=service,
            requests=len(windows[service]),
            retries=retries[service],
            retry_ratio=_ratio(retries[service], len(windows[service])),
            state=states[service],
        )
        for service in services
    )
    return RetryBudgetReport(transitions=tuple(transitions), services=final)


def _ratio(retries: int, requests: int) -> float:
    return retries / requests if requests else 0.0


def _circuit_state(requests: int, retries: int, budget: RetryBudget) -> str:
    if requests >= budget.min_requests and _ratio(retries, requests) > budget.max_retry_ratio:
        return OPEN
    return CLOSED
