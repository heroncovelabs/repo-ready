"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each :class:`RetryRecord` is one request attempt to a service, flagged as a
retry or a first attempt.  ``evaluate_retry_budgets`` replays the records in
timestamp order and, for every service, keeps a sliding window of the attempts
whose timestamp lies in ``(t - window_s, t]``.  After all attempts sharing a
timestamp have been added, the window's retry ratio is compared against the
service's :class:`ServiceBudget`:

* the circuit opens when the window holds at least ``min_requests`` attempts
  and ``retries / requests`` is strictly greater than ``max_retry_ratio``;
* the circuit closes again as soon as that condition no longer holds.

Evaluating once per distinct timestamp makes the result independent of the
input order of the records.  Reports are sorted by service name and the
transitions of each service are listed in chronological order.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import groupby
from typing import Any

RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


@dataclass(frozen=True)
class RetryRecord:
    """A single request attempt observed for ``service`` at ``timestamp``."""

    service: str
    timestamp: float
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_number("timestamp", self.timestamp, allow_zero=True)
        if not isinstance(self.retry, bool):
            raise TypeError(f"retry must be a bool, got {type(self.retry).__name__}")


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is the highest tolerated share of retries in the window
    (``0.0`` to ``1.0`` inclusive); ``min_requests`` is the smallest window size
    that may open the circuit, so a handful of attempts cannot trip it alone.
    """

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_number("max_retry_ratio", self.max_retry_ratio, allow_zero=True)
        if self.max_retry_ratio > 1:
            raise ValueError(f"max_retry_ratio must be at most 1, got {self.max_retry_ratio!r}")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError(
                f"min_requests must be an int, got {type(self.min_requests).__name__}"
            )
        if self.min_requests < 1:
            raise ValueError(f"min_requests must be at least 1, got {self.min_requests}")


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state for a service at ``timestamp``."""

    timestamp: float
    circuit_open: bool
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class RetryBudgetReport:
    """Final window state and circuit history of one service.

    ``requests``, ``retries`` and ``retry_ratio`` describe the window as of the
    service's last record; they are all zero when the service had no records.
    """

    service: str
    max_retry_ratio: float
    requests: int
    retries: int
    retry_ratio: float
    circuit_open: bool
    transitions: tuple[CircuitTransition, ...]

    @property
    def within_budget(self) -> bool:
        """Return ``True`` when the final window does not exceed the budget."""
        return self.retry_ratio <= self.max_retry_ratio


def parse_record(raw: Mapping[str, Any]) -> RetryRecord:
    """Build a :class:`RetryRecord` from a mapping with exactly the record keys."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"record must be a mapping, got {type(raw).__name__}")
    keys = set(raw)
    missing = RECORD_KEYS - keys
    if missing:
        raise ValueError(f"record is missing keys: {', '.join(sorted(missing))}")
    unknown = keys - RECORD_KEYS
    if unknown:
        raise ValueError(f"record has unknown keys: {', '.join(sorted(map(str, unknown)))}")
    return RetryRecord(service=raw["service"], timestamp=raw["timestamp"], retry=raw["retry"])


def evaluate_retry_budgets(
    records: Iterable[RetryRecord | Mapping[str, Any]],
    budgets: Iterable[ServiceBudget],
    *,
    window_s: float,
) -> tuple[RetryBudgetReport, ...]:
    """Replay ``records`` against ``budgets`` and report each budgeted service.

    Mapping records are validated with :func:`parse_record`.  Every record must
    belong to a budgeted service and each service may be budgeted only once.
    Malformed records raise ``TypeError`` or ``ValueError`` naming their index.
    """
    _check_number("window_s", window_s, allow_zero=False)
    budget_by_service: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise TypeError(f"budget must be a ServiceBudget, got {type(budget).__name__}")
        if budget.service in budget_by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        budget_by_service[budget.service] = budget

    by_service: dict[str, list[RetryRecord]] = {service: [] for service in budget_by_service}
    for index, raw in enumerate(records):
        record = _coerce_record(index, raw)
        if record.service not in by_service:
            raise ValueError(f"record {index}: no budget for service {record.service!r}")
        by_service[record.service].append(record)

    return tuple(
        _replay(budget_by_service[service], by_service[service], window_s)
        for service in sorted(by_service)
    )


def _replay(
    budget: ServiceBudget, records: list[RetryRecord], window_s: float
) -> RetryBudgetReport:
    window: deque[RetryRecord] = deque()
    retries = 0
    circuit_open = False
    transitions: list[CircuitTransition] = []
    records = sorted(records, key=lambda record: record.timestamp)
    for timestamp, group in groupby(records, key=lambda record: record.timestamp):
        for record in group:
            window.append(record)
            retries += record.retry
        while window[0].timestamp <= timestamp - window_s:
            retries -= window.popleft().retry
        ratio = retries / len(window)
        exceeded = len(window) >= budget.min_requests and ratio > budget.max_retry_ratio
        if exceeded != circuit_open:
            circuit_open = exceeded
            transitions.append(
                CircuitTransition(timestamp, circuit_open, len(window), retries, ratio)
            )
    return RetryBudgetReport(
        service=budget.service,
        max_retry_ratio=budget.max_retry_ratio,
        requests=len(window),
        retries=retries,
        retry_ratio=retries / len(window) if window else 0.0,
        circuit_open=circuit_open,
        transitions=tuple(transitions),
    )


def _coerce_record(index: int, raw: object) -> RetryRecord:
    if isinstance(raw, RetryRecord):
        return raw
    try:
        return parse_record(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"record {index}: {exc}") from exc


def _check_service(service: object) -> None:
    if not isinstance(service, str):
        raise TypeError(f"service must be a str, got {type(service).__name__}")
    if not service.strip():
        raise ValueError("service must be a non-empty string")


def _check_number(name: str, value: object, *, allow_zero: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if value < 0 or (value == 0 and not allow_zero):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
