"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  :func:`evaluate_retry_budgets` replays request records
against one :class:`RetryBudget` per service.  Raw records are mappings with:

- ``service``: non-empty service name, required;
- ``timestamp``: non-negative, finite number of seconds, required;
- ``retry``: ``True`` when the request was a retry, required.

For every record the service's window holds the requests whose timestamp lies
in ``(timestamp - window_s, timestamp]``; a request exactly ``window_s`` old
has left the window.  The retry ratio is ``retries / requests`` in that window.
The circuit is ``open`` while the window holds at least ``min_requests``
requests and the ratio is strictly above ``max_retry_ratio``; otherwise it is
``closed``.  Every state change is reported as a :class:`CircuitTransition`.

Records are replayed in timestamp order; ties keep their input order, so the
result is deterministic.  Transitions are ordered by timestamp then service,
and service summaries by service name.  Malformed records, unknown services
and invalid budgets raise :class:`ValueError`.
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
    "RequestRecord",
    "RetryBudget",
    "RetryBudgetReport",
    "ServiceStatus",
    "evaluate_retry_budgets",
    "parse_records",
]

CLOSED = "closed"
OPEN = "open"


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class RetryBudget:
    """Error budget for one service."""

    service: str
    max_retry_ratio: float
    window_s: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.service, str) or not self.service.strip():
            raise ValueError("budget service must be a non-empty string")
        if not _is_number(self.max_retry_ratio) or not 0.0 <= self.max_retry_ratio <= 1.0:
            raise ValueError(
                f"budget {self.service!r}: max_retry_ratio must be a number in [0, 1]"
            )
        if (
            not _is_number(self.window_s)
            or not math.isfinite(self.window_s)
            or self.window_s <= 0
        ):
            raise ValueError(
                f"budget {self.service!r}: window_s must be a positive finite number"
            )
        if (
            not isinstance(self.min_requests, int)
            or isinstance(self.min_requests, bool)
            or self.min_requests < 1
        ):
            raise ValueError(
                f"budget {self.service!r}: min_requests must be an integer >= 1"
            )


@dataclass(frozen=True)
class RequestRecord:
    """One observed request."""

    service: str
    timestamp: float
    retry: bool


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change caused by the record at ``timestamp``."""

    service: str
    timestamp: float
    state: str
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceStatus:
    """Window totals and circuit state after a service's last record."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    state: str


@dataclass(frozen=True)
class RetryBudgetReport:
    """Result of :func:`evaluate_retry_budgets`."""

    transitions: tuple[CircuitTransition, ...]
    services: tuple[ServiceStatus, ...]

    @property
    def open_services(self) -> tuple[str, ...]:
        """Services whose circuit is open at the end of the replay."""
        return tuple(s.service for s in self.services if s.state == OPEN)


def _parse_record(index: int, item: object) -> RequestRecord:
    if not isinstance(item, Mapping):
        raise ValueError(f"record {index}: expected a mapping")
    service = item.get("service")
    if not isinstance(service, str) or not service.strip():
        raise ValueError(f"record {index}: service must be a non-empty string")
    timestamp = item.get("timestamp")
    if not _is_number(timestamp) or not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError(f"record {index}: timestamp must be a non-negative finite number")
    retry = item.get("retry")
    if not isinstance(retry, bool):
        raise ValueError(f"record {index}: retry must be a boolean")
    return RequestRecord(service=service, timestamp=timestamp, retry=retry)


def parse_records(raw: Iterable[Mapping[str, object]]) -> list[RequestRecord]:
    """Validate raw mappings into :class:`RequestRecord` objects, in input order."""
    return [_parse_record(index, item) for index, item in enumerate(raw)]


def _index_budgets(budgets: Iterable[RetryBudget]) -> dict[str, RetryBudget]:
    by_service: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise ValueError("budgets must be RetryBudget instances")
        if budget.service in by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        by_service[budget.service] = budget
    return by_service


def evaluate_retry_budgets(
    records: Iterable[RequestRecord | Mapping[str, object]],
    budgets: Iterable[RetryBudget],
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` and report circuit transitions.

    ``records`` may mix :class:`RequestRecord` objects and raw mappings; the
    mappings are validated with :func:`parse_records`.  Every record's service
    must have a budget.  Services with a budget but no records are omitted
    from the summary.
    """
    by_service = _index_budgets(budgets)
    parsed: list[RequestRecord] = []
    for index, item in enumerate(records):
        record = item if isinstance(item, RequestRecord) else _parse_record(index, item)
        if record.service not in by_service:
            raise ValueError(f"record {index}: no budget for service {record.service!r}")
        parsed.append(record)

    windows: dict[str, deque[RequestRecord]] = {}
    retries: dict[str, int] = {}
    states: dict[str, str] = {}
    transitions: list[CircuitTransition] = []

    for record in sorted(parsed, key=lambda r: r.timestamp):
        budget = by_service[record.service]
        window = windows.setdefault(record.service, deque())
        window.append(record)
        retries[record.service] = retries.get(record.service, 0) + record.retry
        cutoff = record.timestamp - budget.window_s
        while window[0].timestamp <= cutoff:
            retries[record.service] -= window.popleft().retry

        requests = len(window)
        ratio = retries[record.service] / requests
        exceeded = requests >= budget.min_requests and ratio > budget.max_retry_ratio
        state = OPEN if exceeded else CLOSED
        if state != states.get(record.service, CLOSED):
            transitions.append(
                CircuitTransition(
                    service=record.service,
                    timestamp=record.timestamp,
                    state=state,
                    requests=requests,
                    retries=retries[record.service],
                    retry_ratio=ratio,
                )
            )
        states[record.service] = state

    transitions.sort(key=lambda t: (t.timestamp, t.service))
    services = tuple(
        ServiceStatus(
            service=service,
            requests=len(windows[service]),
            retries=retries[service],
            retry_ratio=retries[service] / len(windows[service]),
            state=states[service],
        )
        for service in sorted(windows)
    )
    return RetryBudgetReport(transitions=tuple(transitions), services=services)
