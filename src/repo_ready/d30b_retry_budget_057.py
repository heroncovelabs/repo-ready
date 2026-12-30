"""Sliding-window retry budgets with deterministic circuit transitions (d30b-057).

Each request record is a mapping with exactly three keys::

    {"service": "billing", "timestamp": 12.5, "retry": True}

``service`` is a service name (letters, digits, ``.``, ``_`` or ``-``, starting
with a letter or digit), ``timestamp`` is a finite, non-negative number of
seconds and ``retry`` is a strict boolean marking the attempt as a retry.

:func:`evaluate_retry_budgets` replays the records in timestamp order.  For a
service, the window at time ``t`` holds its attempts with timestamps in
``(t - window_s, t]``.  After all attempts sharing a timestamp are added, the
service's circuit is *open* when the window holds at least ``min_requests``
attempts and its retry ratio is strictly greater than ``max_retry_ratio``, and
*closed* otherwise.  Circuits are evaluated at each of the service's own
timestamps and once more at ``now``.  Because attempts with equal timestamps are
applied together, the result does not depend on input ordering.

Malformed records, budgets and parameters raise :class:`ValueError` (or
:class:`TypeError` for wrong types); no input values are echoed into messages.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

CircuitState = Literal["closed", "open"]

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _validate_service(service: object, label: str) -> str:
    if not isinstance(service, str):
        raise TypeError(f"{label}: service must be a string")
    if _SERVICE_RE.fullmatch(service) is None:
        raise ValueError(f"{label}: service name is malformed")
    return service


def _validate_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{label} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is the highest tolerated share of retries in the window
    (inclusive, within ``[0, 1]``); ``min_requests`` is the minimum number of
    attempts in the window before the circuit may open.
    """

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _validate_service(self.service, "budget")
        ratio = _validate_number(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("max_retry_ratio must be within [0, 1]")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an integer")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")


@dataclass(frozen=True)
class RetryEvent:
    """One validated request attempt."""

    service: str
    timestamp: float
    retry: bool


@dataclass(frozen=True)
class CircuitTransition:
    """A change of a service's circuit state at ``timestamp``."""

    service: str
    timestamp: float
    state: CircuitState
    retry_ratio: float


@dataclass(frozen=True)
class ServiceStatus:
    """Window statistics and circuit state of one service at ``now``."""

    service: str
    attempts: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    state: CircuitState


@dataclass(frozen=True)
class RetryBudgetReport:
    """Result of :func:`evaluate_retry_budgets`.

    ``statuses`` is sorted by service name; ``transitions`` is sorted by
    timestamp, then service name.
    """

    now: float
    window_s: float
    statuses: tuple[ServiceStatus, ...]
    transitions: tuple[CircuitTransition, ...]


def parse_event(record: Mapping[str, Any], index: int = 0) -> RetryEvent:
    """Validate one raw record and return it as a :class:`RetryEvent`."""
    label = f"record {index}"
    if not isinstance(record, Mapping):
        raise TypeError(f"{label} must be a mapping")
    if set(record) != _RECORD_KEYS:
        raise ValueError(f"{label} must have exactly the keys service, timestamp, retry")
    service = _validate_service(record["service"], label)
    timestamp = _validate_number(record["timestamp"], f"{label}: timestamp")
    if timestamp < 0:
        raise ValueError(f"{label}: timestamp must be non-negative")
    retry = record["retry"]
    if not isinstance(retry, bool):
        raise TypeError(f"{label}: retry must be a boolean")
    return RetryEvent(service=service, timestamp=timestamp, retry=retry)


def parse_events(records: Sequence[Mapping[str, Any]]) -> tuple[RetryEvent, ...]:
    """Validate ``records`` and return events sorted by timestamp, then service."""
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    events = [parse_event(record, index) for index, record in enumerate(records)]
    return tuple(sorted(events, key=lambda event: (event.timestamp, event.service)))


def _index_budgets(budgets: Sequence[ServiceBudget]) -> dict[str, ServiceBudget]:
    if isinstance(budgets, (str, bytes)) or not isinstance(budgets, Sequence):
        raise TypeError("budgets must be a sequence of ServiceBudget")
    indexed: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise TypeError("budgets must contain only ServiceBudget instances")
        if budget.service in indexed:
            raise ValueError("duplicate budget for a service")
        indexed[budget.service] = budget
    return indexed


class _Window:
    """Sliding window of one service's attempts."""

    def __init__(self, budget: ServiceBudget, window_s: float) -> None:
        self.budget = budget
        self.window_s = window_s
        self.events: deque[RetryEvent] = deque()
        self.retries = 0
        self.state: CircuitState = "closed"

    def add(self, event: RetryEvent) -> None:
        self.events.append(event)
        self.retries += event.retry

    def advance(self, now: float) -> None:
        cutoff = now - self.window_s
        while self.events and self.events[0].timestamp <= cutoff:
            self.retries -= self.events.popleft().retry

    @property
    def ratio(self) -> float:
        return self.retries / len(self.events) if self.events else 0.0

    def evaluate(self) -> CircuitState:
        over = self.ratio > self.budget.max_retry_ratio
        return "open" if over and len(self.events) >= self.budget.min_requests else "closed"


def evaluate_retry_budgets(
    records: Sequence[Mapping[str, Any]],
    budgets: Sequence[ServiceBudget],
    *,
    window_s: float,
    now: float | None = None,
) -> RetryBudgetReport:
    """Replay ``records`` against per-service ``budgets`` over a sliding window.

    ``now`` defaults to the latest record timestamp (``0.0`` without records)
    and must not precede any record.  Every record's service needs a budget.
    """
    window = _validate_number(window_s, "window_s")
    if window <= 0:
        raise ValueError("window_s must be positive")
    indexed = _index_budgets(budgets)
    events = parse_events(records)
    if any(event.service not in indexed for event in events):
        raise ValueError("a record references a service without a budget")

    latest = events[-1].timestamp if events else 0.0
    if now is None:
        end = latest
    else:
        end = _validate_number(now, "now")
        if end < 0:
            raise ValueError("now must be non-negative")
        if end < latest:
            raise ValueError("now must not precede any record")

    windows = {name: _Window(budget, window) for name, budget in indexed.items()}
    transitions: list[CircuitTransition] = []

    def step(service: str, timestamp: float) -> None:
        tracker = windows[service]
        tracker.advance(timestamp)
        new_state = tracker.evaluate()
        if new_state != tracker.state:
            tracker.state = new_state
            transitions.append(
                CircuitTransition(service, timestamp, new_state, tracker.ratio)
            )

    for position, event in enumerate(events):
        windows[event.service].add(event)
        following = events[position + 1] if position + 1 < len(events) else None
        if following is None or (following.timestamp, following.service) != (
            event.timestamp,
            event.service,
        ):
            step(event.service, event.timestamp)

    for service in sorted(windows):
        step(service, end)

    statuses = tuple(
        ServiceStatus(
            service=service,
            attempts=len(windows[service].events),
            retries=windows[service].retries,
            retry_ratio=windows[service].ratio,
            max_retry_ratio=float(windows[service].budget.max_retry_ratio),
            state=windows[service].state,
        )
        for service in sorted(windows)
    )
    return RetryBudgetReport(
        now=end,
        window_s=window,
        statuses=statuses,
        transitions=tuple(transitions),
    )
