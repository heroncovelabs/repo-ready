"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  :func:`evaluate_retry_budgets` replays request
records against one :class:`RetryBudget` per service.  A record is either a
:class:`RequestRecord` or a mapping with:

- ``service``: the service that issued the request, required;
- ``timestamp``: non-negative seconds, required;
- ``retry``: ``True`` when the request was a retry, required.

For every record the service's window holds the requests with a timestamp in
``(timestamp - window_s, timestamp]``.  The budget is breached while the
window holds at least ``min_requests`` requests and its retry ratio is
strictly above ``max_retry_ratio``.  The circuit opens on the first breaching
record and closes on the first record that no longer breaches; each change is
reported as a :class:`CircuitTransition`.

Records are replayed in ``(timestamp, service, retry)`` order and reports are
ordered by service name, so the output does not depend on input order.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CircuitTransition",
    "RequestRecord",
    "RetryBudget",
    "ServiceBudgetReport",
    "evaluate_retry_budgets",
]

CIRCUIT_OPEN = "open"
CIRCUIT_CLOSED = "closed"


def _require_service(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what}: service must be a non-empty string, got {value!r}")
    return value.strip()


def _require_number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    return value


@dataclass(frozen=True)
class RetryBudget:
    """Error budget for one service; validated on construction."""

    service: str
    max_retry_ratio: float
    window_s: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "service", _require_service(self.service, "budget"))
        ratio = _require_number(self.max_retry_ratio, "max_retry_ratio")
        if not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        if _require_number(self.window_s, "window_s") <= 0:
            raise ValueError(f"window_s must be positive, got {self.window_s!r}")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int) or self.min_requests < 1:
            raise ValueError(f"min_requests must be an integer >= 1, got {self.min_requests!r}")


@dataclass(frozen=True)
class RequestRecord:
    """One request observed for a service; validated on construction."""

    service: str
    timestamp: float
    retry: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "service", _require_service(self.service, "record"))
        if _require_number(self.timestamp, "timestamp") < 0:
            raise ValueError(f"timestamp must be non-negative, got {self.timestamp!r}")
        if not isinstance(self.retry, bool):
            raise ValueError(f"retry must be a bool, got {self.retry!r}")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> RequestRecord:
        if not isinstance(raw, Mapping):
            raise ValueError(f"record must be a mapping, got {raw!r}")
        missing = [key for key in ("service", "timestamp", "retry") if key not in raw]
        if missing:
            raise ValueError(f"record is missing {', '.join(missing)}: {raw!r}")
        return cls(service=raw["service"], timestamp=raw["timestamp"], retry=raw["retry"])  # type: ignore[arg-type]


@dataclass(frozen=True)
class CircuitTransition:
    """The circuit of ``service`` changed to ``state`` at ``timestamp``."""

    service: str
    timestamp: float
    state: str
    retry_ratio: float


@dataclass(frozen=True)
class ServiceBudgetReport:
    """Window totals at the service's last record and its circuit history."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    circuit_open: bool
    transitions: tuple[CircuitTransition, ...]


def _sort_key(record: RequestRecord) -> tuple[float, str, bool]:
    return (record.timestamp, record.service, record.retry)


def _evaluate_service(budget: RetryBudget, records: list[RequestRecord]) -> ServiceBudgetReport:
    window: deque[RequestRecord] = deque()
    retries = 0
    ratio = 0.0
    circuit_open = False
    transitions: list[CircuitTransition] = []
    for record in records:
        window.append(record)
        retries += record.retry
        while window[0].timestamp <= record.timestamp - budget.window_s:
            retries -= window.popleft().retry
        ratio = retries / len(window)
        breached = len(window) >= budget.min_requests and ratio > budget.max_retry_ratio
        if breached != circuit_open:
            circuit_open = breached
            state = CIRCUIT_OPEN if breached else CIRCUIT_CLOSED
            transitions.append(CircuitTransition(budget.service, record.timestamp, state, ratio))
    return ServiceBudgetReport(
        service=budget.service,
        requests=len(window),
        retries=retries,
        retry_ratio=ratio,
        circuit_open=circuit_open,
        transitions=tuple(transitions),
    )


def evaluate_retry_budgets(
    records: Iterable[RequestRecord | Mapping[str, object]],
    budgets: Iterable[RetryBudget],
) -> list[ServiceBudgetReport]:
    """Replay ``records`` against ``budgets`` and report each budgeted service.

    Raises ``ValueError`` for duplicate budgets, malformed records and records
    of a service without a budget.  Services without records report an empty,
    closed window.
    """
    by_service: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise ValueError(f"budget must be a RetryBudget, got {budget!r}")
        if budget.service in by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        by_service[budget.service] = budget

    grouped: dict[str, list[RequestRecord]] = {service: [] for service in by_service}
    for raw in records:
        record = raw if isinstance(raw, RequestRecord) else RequestRecord.from_mapping(raw)
        if record.service not in grouped:
            raise ValueError(f"no retry budget for service {record.service!r}")
        grouped[record.service].append(record)

    return [
        _evaluate_service(by_service[service], sorted(grouped[service], key=_sort_key))
        for service in sorted(by_service)
    ]
