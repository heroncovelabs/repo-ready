"""Sliding-window retry budgets with deterministic circuit transitions.

Each :class:`RetryRecord` is one request to a service at an integer timestamp
(seconds), flagged as either a first attempt or a retry.  For every record,
:func:`evaluate_retry_budgets` looks at the service's records inside the
sliding window ``(timestamp - window_s, timestamp]`` and compares the retry
ratio ``retries / total`` with the service's :class:`ServiceBudget`:

* a closed circuit opens when the window holds at least ``min_requests``
  records and the ratio is strictly greater than ``max_retry_ratio``;
* an open circuit closes again once the ratio is within budget or the window
  holds fewer than ``min_requests`` records.

Records are processed in ``(timestamp, service, retry)`` order, so the result
does not depend on the order of the input.  Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

CircuitState = Literal["closed", "open"]

CLOSED: CircuitState = "closed"
OPEN: CircuitState = "open"

_SERVICE_RE = re.compile(r"[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _check_service(service: object) -> str:
    if not isinstance(service, str):
        raise TypeError(f"service must be a str, got {type(service).__name__}")
    if not _SERVICE_RE.fullmatch(service):
        raise ValueError(f"invalid service name: {service!r}")
    return service


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class RetryRecord:
    """One request to ``service`` at ``timestamp``; ``retry`` marks a retry."""

    service: str
    timestamp: int
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.retry, bool):
            raise TypeError(f"retry must be a bool, got {type(self.retry).__name__}")


@dataclass(frozen=True)
class ServiceBudget:
    """Maximum tolerated retry ratio for one service."""

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError(
                f"max_retry_ratio must be a number, got {type(ratio).__name__}"
            )
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio}")
        _check_int("min_requests", self.min_requests, 1)


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state caused by the record at ``timestamp``."""

    service: str
    timestamp: int
    state: CircuitState
    retries: int
    total: int
    ratio: float


@dataclass(frozen=True)
class ServiceStatus:
    """Final circuit state and last observed window of one service."""

    service: str
    state: CircuitState
    retries: int
    total: int
    ratio: float


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions in processing order and statuses sorted by service."""

    transitions: tuple[CircuitTransition, ...]
    statuses: tuple[ServiceStatus, ...]

    @property
    def open_services(self) -> tuple[str, ...]:
        return tuple(s.service for s in self.statuses if s.state == OPEN)


def parse_record(raw: Mapping[str, Any]) -> RetryRecord:
    """Build a :class:`RetryRecord` from a mapping with exactly the record keys."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"record must be a mapping, got {type(raw).__name__}")
    keys = set(raw)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        extra = sorted(keys - _RECORD_KEYS, key=str)
        raise ValueError(f"malformed record: missing={missing} unexpected={extra}")
    return RetryRecord(raw["service"], raw["timestamp"], raw["retry"])


def parse_records(raws: Iterable[Mapping[str, Any]]) -> list[RetryRecord]:
    """Parse every mapping, naming the offending index on failure."""
    records = []
    for index, raw in enumerate(raws):
        try:
            records.append(parse_record(raw))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
    return records


def _ratio(retries: int, total: int) -> float:
    return retries / total if total else 0.0


def evaluate_retry_budgets(
    records: Iterable[RetryRecord],
    budgets: Iterable[ServiceBudget],
    window_s: int,
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` over a ``window_s`` second window."""
    _check_int("window_s", window_s, 1)
    budget_by_service: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise TypeError(f"expected ServiceBudget, got {type(budget).__name__}")
        if budget.service in budget_by_service:
            raise ValueError(f"duplicate budget for service: {budget.service!r}")
        budget_by_service[budget.service] = budget

    ordered = list(records)
    for record in ordered:
        if not isinstance(record, RetryRecord):
            raise TypeError(f"expected RetryRecord, got {type(record).__name__}")
        if record.service not in budget_by_service:
            raise ValueError(f"no budget for service: {record.service!r}")
    ordered.sort(key=lambda r: (r.timestamp, r.service, r.retry))

    windows: dict[str, deque[RetryRecord]] = {s: deque() for s in budget_by_service}
    retries: dict[str, int] = dict.fromkeys(budget_by_service, 0)
    states: dict[str, CircuitState] = dict.fromkeys(budget_by_service, CLOSED)
    transitions: list[CircuitTransition] = []

    for record in ordered:
        service = record.service
        window = windows[service]
        window.append(record)
        retries[service] += record.retry
        while window[0].timestamp <= record.timestamp - window_s:
            retries[service] -= window.popleft().retry

        budget = budget_by_service[service]
        total = len(window)
        ratio = _ratio(retries[service], total)
        exceeded = total >= budget.min_requests and ratio > budget.max_retry_ratio
        new_state = OPEN if exceeded else CLOSED
        if new_state != states[service]:
            states[service] = new_state
            transitions.append(
                CircuitTransition(
                    service, record.timestamp, new_state, retries[service], total, ratio
                )
            )

    statuses = tuple(
        ServiceStatus(
            service,
            states[service],
            retries[service],
            len(windows[service]),
            _ratio(retries[service], len(windows[service])),
        )
        for service in sorted(budget_by_service)
    )
    return RetryBudgetReport(tuple(transitions), statuses)
