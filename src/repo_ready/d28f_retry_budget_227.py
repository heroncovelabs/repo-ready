"""Track sliding-window retry ratios against per-service retry budgets.

Pure standard library.  :func:`evaluate_retry_budgets` takes request records
as mappings with:

- ``service``: the service the request was sent to, required;
- ``timestamp``: seconds (int or float, finite, non-negative), required;
- ``retry``: ``True`` when the request was a retry, required.

Each service has a :class:`RetryBudget`.  At every distinct timestamp the
service's sliding window holds the records with ``now - window_s < timestamp
<= now``; all records sharing a timestamp are applied together, so the result
does not depend on input order.  The circuit:

- opens when the window holds at least ``min_requests`` requests and its
  retry ratio is strictly above ``max_retry_ratio``;
- closes again at the first later timestamp where that no longer holds.

Transitions are only evaluated at record timestamps.  Reports are ordered by
service name.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import groupby

__all__ = [
    "CLOSED",
    "OPEN",
    "CircuitTransition",
    "RequestRecord",
    "RetryBudget",
    "ServiceReport",
    "evaluate_retry_budgets",
    "parse_record",
]

CLOSED = "closed"
OPEN = "open"


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_service(service: object) -> None:
    if not isinstance(service, str) or not service.strip():
        raise ValueError(f"service must be a non-empty string, got {service!r}")


@dataclass(frozen=True)
class RetryBudget:
    """Retry budget of one service over a sliding window of ``window_s``."""

    service: str
    max_retry_ratio: float
    window_s: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if not _is_real(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        window = self.window_s
        if not _is_real(window) or not math.isfinite(window) or window <= 0:
            raise ValueError(f"window_s must be a positive finite number, got {window!r}")
        minimum = self.min_requests
        if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 1:
            raise ValueError(f"min_requests must be an integer >= 1, got {minimum!r}")


@dataclass(frozen=True)
class RequestRecord:
    """One request sent to ``service`` at ``timestamp``."""

    service: str
    timestamp: float
    retry: bool


@dataclass(frozen=True)
class CircuitTransition:
    """The circuit of ``service`` switched to ``state`` at ``timestamp``."""

    service: str
    timestamp: float
    state: str
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceReport:
    """Window counts and circuit state of a service after its last record."""

    service: str
    state: str
    requests: int
    retries: int
    retry_ratio: float
    transitions: tuple[CircuitTransition, ...] = ()


def parse_record(item: Mapping[str, object]) -> RequestRecord:
    """Validate a raw record mapping; raise :class:`ValueError` if malformed."""
    if not isinstance(item, Mapping):
        raise ValueError(f"record must be a mapping, got {item!r}")
    service = item.get("service")
    _check_service(service)
    timestamp = item.get("timestamp")
    if not _is_real(timestamp) or not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError(f"timestamp must be a finite number >= 0, got {timestamp!r}")
    retry = item.get("retry")
    if not isinstance(retry, bool):
        raise ValueError(f"retry must be a bool, got {retry!r}")
    return RequestRecord(service=service, timestamp=timestamp, retry=retry)


def _ratio(requests: int, retries: int) -> float:
    return retries / requests if requests else 0.0


def _evaluate_service(budget: RetryBudget, records: list[RequestRecord]) -> ServiceReport:
    window: deque[RequestRecord] = deque()
    retries = 0
    state = CLOSED
    transitions: list[CircuitTransition] = []
    for now, batch in groupby(records, key=lambda r: r.timestamp):
        for record in batch:
            window.append(record)
            retries += record.retry
        while window[0].timestamp <= now - budget.window_s:
            retries -= window.popleft().retry
        ratio = _ratio(len(window), retries)
        exceeded = len(window) >= budget.min_requests and ratio > budget.max_retry_ratio
        new_state = OPEN if exceeded else CLOSED
        if new_state != state:
            state = new_state
            transitions.append(
                CircuitTransition(budget.service, now, state, len(window), retries, ratio)
            )
    return ServiceReport(
        service=budget.service,
        state=state,
        requests=len(window),
        retries=retries,
        retry_ratio=_ratio(len(window), retries),
        transitions=tuple(transitions),
    )


def evaluate_retry_budgets(
    records: Iterable[Mapping[str, object]], budgets: Iterable[RetryBudget]
) -> list[ServiceReport]:
    """Replay ``records`` against ``budgets`` and report each budgeted service.

    Raises :class:`ValueError` for malformed records, duplicate budgets, or
    records of a service without a budget.
    """
    by_service: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise ValueError(f"budget must be a RetryBudget, got {budget!r}")
        if budget.service in by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        by_service[budget.service] = budget

    grouped: dict[str, list[RequestRecord]] = {service: [] for service in by_service}
    for item in records:
        record = parse_record(item)
        if record.service not in grouped:
            raise ValueError(f"no retry budget for service {record.service!r}")
        grouped[record.service].append(record)

    return [
        _evaluate_service(by_service[service], sorted(grouped[service], key=lambda r: r.timestamp))
        for service in sorted(by_service)
    ]
