"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  Each service has a :class:`RetryBudget`:

- ``window_s``: length of the sliding window in seconds;
- ``max_retry_ratio``: the largest tolerated share of retries among all
  requests in the window, between 0 and 1 inclusive;
- ``min_requests``: the circuit never opens on fewer requests than this;
- ``cooldown_s``: once open, the circuit stays open at least this long.

:func:`evaluate_retry_budgets` replays :class:`RequestRecord` items (or
mappings parsed with :func:`parse_records`) per service in timestamp order.
After all records sharing a timestamp ``t`` are added, the window holds the
records with ``t - window_s < timestamp <= t``.  The circuit opens when the
window has at least ``min_requests`` requests and its retry ratio exceeds
``max_retry_ratio``; it closes again at the first evaluation where the ratio
is within budget and ``cooldown_s`` seconds have passed since it opened.

Ratios are compared exactly with :class:`fractions.Fraction`, and records
sharing a timestamp are evaluated together, so the result does not depend on
input order or floating-point rounding.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "CLOSED",
    "OPEN",
    "CircuitTransition",
    "RequestRecord",
    "RetryBudget",
    "RetryBudgetReport",
    "ServiceBudgetStatus",
    "evaluate_retry_budgets",
    "parse_records",
]

OPEN = "open"
CLOSED = "closed"

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _check_service(service: object) -> None:
    if not isinstance(service, str) or not _SERVICE_RE.fullmatch(service):
        raise ValueError(f"invalid service name: {service!r}")


def _check_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class RetryBudget:
    """Error budget for one service."""

    service: str
    window_s: int
    max_retry_ratio: float
    min_requests: int = 1
    cooldown_s: int = 0

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("window_s", self.window_s, 1)
        _check_int("min_requests", self.min_requests, 1)
        _check_int("cooldown_s", self.cooldown_s, 0)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be between 0 and 1, got {ratio!r}")

    def is_exceeded(self, requests: int, retries: int) -> bool:
        """Return whether ``retries`` out of ``requests`` breaks this budget."""
        if requests < self.min_requests:
            return False
        # ``str`` keeps the decimal the caller wrote: 0.3 means exactly 3/10.
        return Fraction(retries, requests) > Fraction(str(self.max_retry_ratio))


@dataclass(frozen=True)
class RequestRecord:
    """One request to ``service`` at ``timestamp`` (whole seconds)."""

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.is_retry, bool):
            raise ValueError(f"is_retry must be a bool, got {self.is_retry!r}")


@dataclass(frozen=True)
class CircuitTransition:
    """The circuit of ``service`` switched to ``state`` at ``timestamp``."""

    service: str
    timestamp: int
    state: str
    requests: int
    retries: int


@dataclass(frozen=True)
class ServiceBudgetStatus:
    """Window contents and circuit state after a service's last record."""

    service: str
    state: str
    requests: int
    retries: int

    @property
    def ratio(self) -> float:
        """Share of retries in the window; 0.0 for an empty window."""
        return self.retries / self.requests if self.requests else 0.0


@dataclass(frozen=True)
class RetryBudgetReport:
    """Statuses sorted by service; transitions by timestamp, then service."""

    statuses: tuple[ServiceBudgetStatus, ...]
    transitions: tuple[CircuitTransition, ...]

    @property
    def open_services(self) -> tuple[str, ...]:
        """Services whose circuit ended open, sorted."""
        return tuple(s.service for s in self.statuses if s.state == OPEN)


def parse_records(items: Iterable[Mapping[str, Any]]) -> list[RequestRecord]:
    """Parse mappings with exactly ``service``, ``timestamp`` and ``retry`` keys."""
    records = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {item!r}")
        keys = set(item)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys, key=str)
            unknown = sorted(keys - _RECORD_KEYS, key=str)
            raise ValueError(f"record {index} has missing keys {missing} and unknown keys {unknown}")
        try:
            records.append(RequestRecord(item["service"], item["timestamp"], item["retry"]))
        except ValueError as error:
            raise ValueError(f"record {index}: {error}") from None
    return records


def evaluate_retry_budgets(
    records: Iterable[RequestRecord],
    budgets: Iterable[RetryBudget],
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` and report circuit transitions.

    Every record must belong to a service with exactly one budget.
    """
    budget_by_service: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise TypeError(f"expected RetryBudget, got {budget!r}")
        if budget.service in budget_by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        budget_by_service[budget.service] = budget

    # service -> timestamp -> [requests, retries]
    buckets: dict[str, dict[int, list[int]]] = {}
    for record in records:
        if not isinstance(record, RequestRecord):
            raise TypeError(f"expected RequestRecord, got {record!r}")
        if record.service not in budget_by_service:
            raise ValueError(f"no budget for service {record.service!r}")
        counts = buckets.setdefault(record.service, {}).setdefault(record.timestamp, [0, 0])
        counts[0] += 1
        counts[1] += record.is_retry

    statuses = []
    transitions: list[CircuitTransition] = []
    for service in sorted(budget_by_service):
        status = _replay(budget_by_service[service], buckets.get(service, {}), transitions)
        statuses.append(status)
    transitions.sort(key=lambda t: (t.timestamp, t.service))
    return RetryBudgetReport(statuses=tuple(statuses), transitions=tuple(transitions))


def _replay(
    budget: RetryBudget,
    buckets: Mapping[int, list[int]],
    transitions: list[CircuitTransition],
) -> ServiceBudgetStatus:
    window: deque[tuple[int, int, int]] = deque()
    requests = retries = 0
    state = CLOSED
    opened_at = 0
    for timestamp in sorted(buckets):
        added_requests, added_retries = buckets[timestamp]
        window.append((timestamp, added_requests, added_retries))
        requests += added_requests
        retries += added_retries
        while window[0][0] <= timestamp - budget.window_s:
            _, old_requests, old_retries = window.popleft()
            requests -= old_requests
            retries -= old_retries

        exceeded = budget.is_exceeded(requests, retries)
        if state == CLOSED and exceeded:
            state, opened_at = OPEN, timestamp
        elif state == OPEN and not exceeded and timestamp - opened_at >= budget.cooldown_s:
            state = CLOSED
        else:
            continue
        transitions.append(CircuitTransition(budget.service, timestamp, state, requests, retries))
    return ServiceBudgetStatus(budget.service, state, requests, retries)
