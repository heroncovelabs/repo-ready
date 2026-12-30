"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library (variant d30a-247).  :func:`evaluate_retry_budgets`
takes request records, as mappings or :class:`RequestEvent` instances, with:

- ``service``: the service name, required;
- ``timestamp``: whole seconds since an arbitrary epoch, a non-negative int;
- ``retry``: ``True`` when the request was a retry, ``False`` otherwise.

Each service needs a :class:`ServiceBudget` giving the largest tolerated
retry ratio and the fewest requests in the window before the budget applies.
A request at ``e`` is in the window at time ``t`` when
``t - window_s < e <= t``.

Records are processed by ascending timestamp.  At each timestamp all records
for that instant are added first, then every service seen at that instant is
evaluated, in service-name order.  A service's circuit is open exactly while
its window holds at least ``min_requests`` requests and
``retries / requests`` exceeds ``max_retry_ratio``; each change of state is
reported as a :class:`CircuitTransition`.  Because records sharing a
timestamp are evaluated together, the result does not depend on input order.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "CircuitTransition",
    "RequestEvent",
    "RetryBudgetReport",
    "ServiceBudget",
    "ServiceStatus",
    "evaluate_retry_budgets",
    "parse_request_event",
]

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


@dataclass(frozen=True)
class RequestEvent:
    """One request to ``service`` at ``timestamp``; ``retry`` marks a retry."""

    service: str
    timestamp: int
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int(self.timestamp, "timestamp", minimum=0)
        if not isinstance(self.retry, bool):
            raise ValueError(f"retry must be a bool, got {self.retry!r}")


@dataclass(frozen=True)
class ServiceBudget:
    """Error budget for one service."""

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        _check_int(self.min_requests, "min_requests", minimum=1)

    def is_exceeded(self, requests: int, retries: int) -> bool:
        """Return whether ``retries`` out of ``requests`` breaks this budget."""
        if requests < self.min_requests:
            return False
        # Compare exactly so that e.g. 3 retries out of 30 meets a 0.1 budget.
        return Fraction(retries, requests) > Fraction(str(self.max_retry_ratio))


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit changing state after the records at ``timestamp``."""

    service: str
    timestamp: int
    state: str  # "open" or "closed"
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceStatus:
    """A service's window after the last timestamp at which it was seen."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    circuit_open: bool


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions in time order and final statuses ordered by service."""

    transitions: tuple[CircuitTransition, ...]
    statuses: tuple[ServiceStatus, ...]


def parse_request_event(record: Mapping[str, object] | RequestEvent) -> RequestEvent:
    """Validate one record and return it as a :class:`RequestEvent`."""
    if isinstance(record, RequestEvent):
        return record
    if not isinstance(record, Mapping):
        raise ValueError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    missing = sorted(_RECORD_KEYS - keys)
    if missing:
        raise ValueError(f"record is missing {', '.join(missing)}")
    unknown = keys - _RECORD_KEYS
    if unknown:
        raise ValueError(f"record has unknown keys: {', '.join(sorted(map(repr, unknown)))}")
    return RequestEvent(
        service=record["service"],  # type: ignore[arg-type]
        timestamp=record["timestamp"],  # type: ignore[arg-type]
        retry=record["retry"],  # type: ignore[arg-type]
    )


def evaluate_retry_budgets(
    records: Iterable[Mapping[str, object] | RequestEvent],
    budgets: Iterable[ServiceBudget],
    *,
    window_s: int,
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` over a ``window_s`` second window.

    Raises :class:`ValueError` for a malformed record, a record for a service
    without a budget, a duplicate budget or a ``window_s`` below one second.
    """
    _check_int(window_s, "window_s", minimum=1)
    budget_by_service: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise ValueError(f"budget must be a ServiceBudget, got {type(budget).__name__}")
        if budget.service in budget_by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        budget_by_service[budget.service] = budget

    by_timestamp: dict[int, list[RequestEvent]] = {}
    for record in records:
        event = parse_request_event(record)
        if event.service not in budget_by_service:
            raise ValueError(f"no budget for service {event.service!r}")
        by_timestamp.setdefault(event.timestamp, []).append(event)

    windows: dict[str, deque[RequestEvent]] = {}
    retries: dict[str, int] = {}
    open_services: set[str] = set()
    transitions: list[CircuitTransition] = []
    statuses: dict[str, ServiceStatus] = {}

    for timestamp in sorted(by_timestamp):
        seen = set()
        for event in by_timestamp[timestamp]:
            windows.setdefault(event.service, deque()).append(event)
            retries[event.service] = retries.get(event.service, 0) + event.retry
            seen.add(event.service)
        for service in sorted(seen):
            window = windows[service]
            while window[0].timestamp <= timestamp - window_s:
                retries[service] -= window.popleft().retry
            requests, retried = len(window), retries[service]
            ratio = retried / requests
            is_open = budget_by_service[service].is_exceeded(requests, retried)
            if is_open != (service in open_services):
                if is_open:
                    open_services.add(service)
                else:
                    open_services.discard(service)
                transitions.append(
                    CircuitTransition(
                        service=service,
                        timestamp=timestamp,
                        state="open" if is_open else "closed",
                        requests=requests,
                        retries=retried,
                        retry_ratio=ratio,
                    )
                )
            statuses[service] = ServiceStatus(
                service=service,
                requests=requests,
                retries=retried,
                retry_ratio=ratio,
                circuit_open=is_open,
            )

    return RetryBudgetReport(
        transitions=tuple(transitions),
        statuses=tuple(statuses[service] for service in sorted(statuses)),
    )


def _check_service(service: object) -> None:
    if not isinstance(service, str) or not _SERVICE_RE.fullmatch(service):
        raise ValueError(f"service must be a name like 'api-gateway', got {service!r}")


def _check_int(value: object, name: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value!r}")
