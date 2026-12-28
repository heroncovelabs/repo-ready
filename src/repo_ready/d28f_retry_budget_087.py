"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library (variant d28f-087).  :func:`parse_retry_events` turns
raw mappings into :class:`RetryEvent` values; each mapping needs:

- ``service``: non-empty service name;
- ``timestamp``: integer seconds, ``>= 0``;
- ``retry``: ``True`` when the request was a retry, ``False`` otherwise.

:func:`evaluate_retry_budgets` replays the events of each service in
timestamp order against its :class:`RetryBudget`.  After all events sharing a
timestamp ``t`` are added, the window holds the events with timestamps in
``(t - window_s, t]``.  The circuit opens when the window has at least
``min_requests`` requests and its retry ratio exceeds ``max_retry_ratio``; it
closes again as soon as that no longer holds.  Grouping by timestamp makes the
result independent of input order, and reports are sorted by service name.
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
    "RetryEvent",
    "ServiceReport",
    "evaluate_retry_budgets",
    "parse_retry_events",
]

CLOSED = "closed"
OPEN = "open"


def _check_service(service: object) -> str:
    if not isinstance(service, str) or not service.strip():
        raise ValueError(f"service must be a non-empty string, got {service!r}")
    return service


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class RetryBudget:
    """Error budget for one service: the highest tolerated retry ratio."""

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        _check_int("min_requests", self.min_requests, 1)


@dataclass(frozen=True)
class RetryEvent:
    """One request to a service, flagged as a retry or a first attempt."""

    service: str
    timestamp: int
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.retry, bool):
            raise ValueError(f"retry must be a boolean, got {self.retry!r}")


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state, with the window figures that caused it."""

    service: str
    timestamp: int
    state: str
    requests: int
    retries: int
    ratio: float


@dataclass(frozen=True)
class ServiceReport:
    """Final window figures and circuit state of one service."""

    service: str
    requests: int
    retries: int
    ratio: float
    state: str
    transitions: tuple[CircuitTransition, ...]


def parse_retry_events(records: Iterable[Mapping[str, object]]) -> list[RetryEvent]:
    """Validate raw records into events; errors name the offending index."""
    events = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {record!r}")
        missing = [key for key in ("service", "timestamp", "retry") if key not in record]
        if missing:
            raise ValueError(f"record {index} is missing {', '.join(missing)}")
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


def _ratio(retries: int, requests: int) -> float:
    return retries / requests if requests else 0.0


def _evaluate_service(
    budget: RetryBudget, events: list[RetryEvent], window_s: int
) -> ServiceReport:
    window: deque[RetryEvent] = deque()
    retries = 0
    state = CLOSED
    transitions = []
    events = sorted(events, key=lambda event: event.timestamp)
    for index, event in enumerate(events):
        window.append(event)
        retries += event.retry
        is_last_at_timestamp = (
            index + 1 == len(events) or events[index + 1].timestamp != event.timestamp
        )
        if not is_last_at_timestamp:
            continue
        while window[0].timestamp <= event.timestamp - window_s:
            retries -= window.popleft().retry
        ratio = _ratio(retries, len(window))
        over_budget = (
            len(window) >= budget.min_requests and ratio > budget.max_retry_ratio
        )
        new_state = OPEN if over_budget else CLOSED
        if new_state != state:
            state = new_state
            transitions.append(
                CircuitTransition(
                    service=budget.service,
                    timestamp=event.timestamp,
                    state=state,
                    requests=len(window),
                    retries=retries,
                    ratio=ratio,
                )
            )
    return ServiceReport(
        service=budget.service,
        requests=len(window),
        retries=retries,
        ratio=_ratio(retries, len(window)),
        state=state,
        transitions=tuple(transitions),
    )


def evaluate_retry_budgets(
    events: Iterable[RetryEvent],
    budgets: Iterable[RetryBudget],
    *,
    window_s: int,
) -> list[ServiceReport]:
    """Replay ``events`` against ``budgets`` and report each budgeted service.

    Every event's service must have exactly one budget; budgeted services
    without events report an empty, closed window.
    """
    _check_int("window_s", window_s, 1)
    by_service: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise ValueError(f"budget must be a RetryBudget, got {budget!r}")
        if budget.service in by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        by_service[budget.service] = budget
    grouped: dict[str, list[RetryEvent]] = {service: [] for service in by_service}
    for event in events:
        if not isinstance(event, RetryEvent):
            raise ValueError(f"event must be a RetryEvent, got {event!r}")
        if event.service not in grouped:
            raise ValueError(f"no budget for service {event.service!r}")
        grouped[event.service].append(event)
    return [
        _evaluate_service(by_service[service], grouped[service], window_s)
        for service in sorted(grouped)
    ]
