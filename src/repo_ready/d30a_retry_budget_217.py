"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each :class:`RetryEvent` is one attempt sent to a service at an integer
``timestamp`` (seconds); ``retry`` marks attempts that repeat an earlier one.
A :class:`ServiceBudget` caps the share of retries a service may send within
a sliding window of ``window_s`` seconds.

The window ending at ``now`` holds the events with
``now - window_s < timestamp <= now``.  A service's circuit is ``"open"`` when
the window holds at least ``min_attempts`` attempts and the retry ratio
(retries / attempts) is strictly greater than ``max_retry_ratio``; otherwise
it is ``"closed"``.

:func:`evaluate_window` reports every budgeted service at a single instant.
:func:`circuit_transitions` replays events in timestamp order and reports
each state change.  All results are sorted, so the same input always yields
the same output regardless of event order.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

CircuitState = Literal["closed", "open"]

CLOSED: CircuitState = "closed"
OPEN: CircuitState = "open"

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_EVENT_KEYS = frozenset({"service", "timestamp", "retry"})


class RetryBudgetError(ValueError):
    """Raised for malformed events, budgets or window parameters."""


def _check_service(service: object) -> str:
    if not isinstance(service, str) or not _SERVICE_RE.fullmatch(service):
        raise RetryBudgetError(f"invalid service name: {service!r}")
    return service


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryBudgetError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise RetryBudgetError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class RetryEvent:
    """One attempt sent to ``service`` at ``timestamp``."""

    service: str
    timestamp: int
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.retry, bool):
            raise RetryBudgetError(f"retry must be a bool, got {self.retry!r}")


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget for one service."""

    service: str
    max_retry_ratio: float
    min_attempts: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise RetryBudgetError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise RetryBudgetError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        _check_int("min_attempts", self.min_attempts, 1)


@dataclass(frozen=True)
class BudgetStatus:
    """Window totals and circuit state of one service at one instant."""

    service: str
    attempts: int
    retries: int
    ratio: float
    state: CircuitState


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state observed at ``timestamp``."""

    timestamp: int
    service: str
    previous: CircuitState
    current: CircuitState
    ratio: float


def parse_event(record: Mapping[str, Any]) -> RetryEvent:
    """Build a :class:`RetryEvent` from a mapping with exactly the event keys."""
    if not isinstance(record, Mapping):
        raise RetryBudgetError(f"event record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _EVENT_KEYS:
        missing = sorted(_EVENT_KEYS - keys, key=str)
        unknown = sorted(keys - _EVENT_KEYS, key=str)
        raise RetryBudgetError(f"malformed event record: missing={missing} unknown={unknown}")
    return RetryEvent(record["service"], record["timestamp"], record["retry"])


def _index_budgets(budgets: Iterable[ServiceBudget]) -> dict[str, ServiceBudget]:
    indexed: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise RetryBudgetError(f"expected ServiceBudget, got {type(budget).__name__}")
        if budget.service in indexed:
            raise RetryBudgetError(f"duplicate budget for service {budget.service!r}")
        indexed[budget.service] = budget
    return dict(sorted(indexed.items()))


def _sorted_events(
    events: Iterable[RetryEvent], budgets: Mapping[str, ServiceBudget]
) -> list[RetryEvent]:
    checked: list[RetryEvent] = []
    for event in events:
        if not isinstance(event, RetryEvent):
            raise RetryBudgetError(f"expected RetryEvent, got {type(event).__name__}")
        if event.service not in budgets:
            raise RetryBudgetError(f"no budget for service {event.service!r}")
        checked.append(event)
    checked.sort(key=lambda event: (event.timestamp, event.service, event.retry))
    return checked


def _status(budget: ServiceBudget, attempts: int, retries: int) -> BudgetStatus:
    ratio = retries / attempts if attempts else 0.0
    is_open = attempts >= budget.min_attempts and ratio > budget.max_retry_ratio
    return BudgetStatus(budget.service, attempts, retries, ratio, OPEN if is_open else CLOSED)


def evaluate_window(
    events: Iterable[RetryEvent],
    budgets: Iterable[ServiceBudget],
    window_s: int,
    now: int,
) -> tuple[BudgetStatus, ...]:
    """Return the status of every budgeted service, sorted by service name."""
    _check_int("window_s", window_s, 1)
    _check_int("now", now, 0)
    indexed = _index_budgets(budgets)
    counts = {service: [0, 0] for service in indexed}
    for event in _sorted_events(events, indexed):
        if now - window_s < event.timestamp <= now:
            totals = counts[event.service]
            totals[0] += 1
            totals[1] += event.retry
    return tuple(_status(indexed[s], attempts, retries) for s, (attempts, retries) in counts.items())


def circuit_transitions(
    events: Iterable[RetryEvent],
    budgets: Iterable[ServiceBudget],
    window_s: int,
) -> tuple[CircuitTransition, ...]:
    """Replay ``events`` and return every circuit state change in order.

    Every circuit starts closed.  After all events sharing a timestamp are
    applied, each budgeted service is re-evaluated in name order, so a
    circuit also closes once enough old retries have left the window.
    """
    _check_int("window_s", window_s, 1)
    indexed = _index_budgets(budgets)
    ordered = _sorted_events(events, indexed)
    states: dict[str, CircuitState] = {service: CLOSED for service in indexed}
    counts = {service: [0, 0] for service in indexed}
    transitions: list[CircuitTransition] = []
    start = end = 0
    while end < len(ordered):
        now = ordered[end].timestamp
        while end < len(ordered) and ordered[end].timestamp == now:
            totals = counts[ordered[end].service]
            totals[0] += 1
            totals[1] += ordered[end].retry
            end += 1
        while ordered[start].timestamp <= now - window_s:
            totals = counts[ordered[start].service]
            totals[0] -= 1
            totals[1] -= ordered[start].retry
            start += 1
        for service, budget in indexed.items():
            status = _status(budget, *counts[service])
            if status.state != states[service]:
                transitions.append(
                    CircuitTransition(now, service, states[service], status.state, status.ratio)
                )
                states[service] = status.state
    return tuple(transitions)
