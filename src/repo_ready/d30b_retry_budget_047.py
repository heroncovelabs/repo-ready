"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  :func:`evaluate_retry_budgets` replays request
events against per-service :class:`ServiceBudget` limits and reports every
deterministic circuit transition plus the final state of each service.

Events are :class:`RetryEvent` instances or mappings with exactly the keys
``timestamp`` (finite, non-negative seconds), ``service`` (a name matching
``[A-Za-z0-9][A-Za-z0-9._-]*``) and ``retry`` (a ``bool``: ``True`` when the
request was a retry).  Every event's service must have a budget.

Budgets are :class:`ServiceBudget` instances or mappings with exactly the
keys ``service``, ``max_retry_ratio`` (a number in ``[0, 1]``) and
``min_requests`` (an ``int`` of at least 1).

Evaluation
----------
The window at time ``t`` holds the events with ``t - window_s < timestamp
<= t``.  Every service is evaluated at each distinct event timestamp, after
all events sharing that timestamp have been added, and finally at ``now``
(default: the latest event timestamp).  A service is *over budget* when its
window holds at least ``min_requests`` requests and ``retries / requests``
exceeds ``max_retry_ratio``; ratios are compared exactly with
:class:`fractions.Fraction`.  A closed circuit opens when the service is over
budget and an open circuit closes when it no longer is.

Results do not depend on the input order of events or budgets: transitions
are ordered by timestamp and then service name, statuses by service name.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "CLOSED",
    "OPEN",
    "CircuitTransition",
    "RetryBudgetReport",
    "RetryEvent",
    "ServiceBudget",
    "ServiceStatus",
    "evaluate_retry_budgets",
]

CLOSED = "closed"
OPEN = "open"

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_EVENT_KEYS = frozenset({"timestamp", "service", "retry"})
_BUDGET_KEYS = frozenset({"service", "max_retry_ratio", "min_requests"})


def _check_service(value: object) -> str:
    if not isinstance(value, str) or _SERVICE_RE.fullmatch(value) is None:
        raise ValueError(f"service must match {_SERVICE_RE.pattern}, got {value!r}")
    return value


def _check_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return value


def _check_timestamp(value: object, field: str = "timestamp") -> float:
    number = _check_number(value, field)
    if number < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return number


@dataclass(frozen=True)
class RetryEvent:
    """One request to ``service`` at ``timestamp``; ``retry`` marks retries."""

    timestamp: float
    service: str
    retry: bool

    def __post_init__(self) -> None:
        _check_timestamp(self.timestamp)
        _check_service(self.service)
        if not isinstance(self.retry, bool):
            raise ValueError(f"retry must be a bool, got {self.retry!r}")


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget of one service."""

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = _check_number(self.max_retry_ratio, "max_retry_ratio")
        if not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise ValueError(f"min_requests must be an int, got {self.min_requests!r}")
        if self.min_requests < 1:
            raise ValueError(f"min_requests must be at least 1, got {self.min_requests!r}")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit changing to ``state`` at ``timestamp`` with its window counts."""

    timestamp: float
    service: str
    state: str
    retries: int
    requests: int
    ratio: float


@dataclass(frozen=True)
class ServiceStatus:
    """Circuit state and window counts of a service at the evaluation end."""

    service: str
    state: str
    retries: int
    requests: int
    ratio: float


@dataclass(frozen=True)
class RetryBudgetReport:
    """Ordered transitions and per-service statuses."""

    now: float
    transitions: tuple[CircuitTransition, ...]
    statuses: tuple[ServiceStatus, ...]


def _records(items: object, name: str) -> list[object]:
    if isinstance(items, (str, bytes, Mapping)) or not isinstance(items, Iterable):
        raise ValueError(f"{name} must be an iterable of records, got {items!r}")
    return list(items)


def _check_keys(record: Mapping[object, object], keys: frozenset[str], kind: str) -> None:
    missing = keys - record.keys()
    unknown = record.keys() - keys
    if missing or unknown:
        raise ValueError(
            f"malformed {kind} {dict(record)!r}: missing {sorted(missing)}, "
            f"unknown {sorted(map(repr, unknown))}"
        )


def _event(record: object) -> RetryEvent:
    if isinstance(record, RetryEvent):
        return record
    if not isinstance(record, Mapping):
        raise ValueError(f"event must be a RetryEvent or mapping, got {record!r}")
    _check_keys(record, _EVENT_KEYS, "event")
    return RetryEvent(record["timestamp"], record["service"], record["retry"])


def _budget(record: object) -> ServiceBudget:
    if isinstance(record, ServiceBudget):
        return record
    if not isinstance(record, Mapping):
        raise ValueError(f"budget must be a ServiceBudget or mapping, got {record!r}")
    _check_keys(record, _BUDGET_KEYS, "budget")
    return ServiceBudget(record["service"], record["max_retry_ratio"], record["min_requests"])


class _Window:
    """Sliding window of ``(timestamp, retry)`` entries for one service."""

    def __init__(self) -> None:
        self.entries: deque[tuple[float, bool]] = deque()
        self.retries = 0

    def add(self, timestamp: float, retry: bool) -> None:
        self.entries.append((timestamp, retry))
        self.retries += retry

    def expire(self, cutoff: float) -> None:
        while self.entries and self.entries[0][0] <= cutoff:
            _, retry = self.entries.popleft()
            self.retries -= retry

    @property
    def requests(self) -> int:
        return len(self.entries)

    @property
    def ratio(self) -> float:
        return self.retries / self.requests if self.entries else 0.0


def _over_budget(window: _Window, budget: ServiceBudget) -> bool:
    if window.requests < budget.min_requests:
        return False
    return Fraction(window.retries, window.requests) > Fraction(budget.max_retry_ratio)


def evaluate_retry_budgets(
    events: Iterable[RetryEvent | Mapping[str, object]],
    budgets: Iterable[ServiceBudget | Mapping[str, object]],
    window_s: float,
    now: float | None = None,
) -> RetryBudgetReport:
    """Replay ``events`` against ``budgets`` over a ``window_s`` sliding window.

    Raises ``ValueError`` for malformed events or budgets, duplicate budgets,
    events for services without a budget, a non-positive ``window_s`` and a
    ``now`` earlier than the latest event.
    """
    window_s = _check_number(window_s, "window_s")
    if window_s <= 0:
        raise ValueError(f"window_s must be positive, got {window_s!r}")

    budget_by_service: dict[str, ServiceBudget] = {}
    for budget in map(_budget, _records(budgets, "budgets")):
        if budget.service in budget_by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        budget_by_service[budget.service] = budget

    parsed = [_event(record) for record in _records(events, "events")]
    for event in parsed:
        if event.service not in budget_by_service:
            raise ValueError(f"no budget for service {event.service!r}")

    latest = max((event.timestamp for event in parsed), default=0)
    if now is None:
        now = latest
    elif _check_timestamp(now, "now") < latest:
        raise ValueError(f"now {now!r} is earlier than the latest event {latest!r}")

    by_time: dict[float, list[RetryEvent]] = {}
    for event in parsed:
        by_time.setdefault(event.timestamp, []).append(event)
    points = sorted(by_time)
    if not points or points[-1] < now:
        points.append(now)

    services = sorted(budget_by_service)
    windows = {service: _Window() for service in services}
    states = dict.fromkeys(services, CLOSED)
    transitions: list[CircuitTransition] = []
    for point in points:
        for event in by_time.get(point, ()):
            windows[event.service].add(event.timestamp, event.retry)
        for service in services:
            window = windows[service]
            window.expire(point - window_s)
            state = OPEN if _over_budget(window, budget_by_service[service]) else CLOSED
            if state != states[service]:
                states[service] = state
                transitions.append(
                    CircuitTransition(
                        point, service, state, window.retries, window.requests, window.ratio
                    )
                )

    statuses = tuple(
        ServiceStatus(
            service, states[service], windows[service].retries,
            windows[service].requests, windows[service].ratio,
        )
        for service in services
    )
    return RetryBudgetReport(now, tuple(transitions), statuses)
