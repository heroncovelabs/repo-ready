"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library (variant d30b-207).  :func:`evaluate_retry_budgets`
takes request records, either :class:`RetryRecord` instances or mappings with
exactly these keys:

- ``service``: the service name, required;
- ``timestamp``: non-negative integer seconds, required;
- ``retry``: ``True`` when the request was a retry, required.

Each service has a :class:`ServiceBudget`: the highest tolerated retry ratio
(retries / requests) over a sliding window of ``window_s`` seconds, plus the
minimum number of requests in the window before the circuit may open.

A service is evaluated at every distinct timestamp of its own records and at
``as_of``.  The window at time ``t`` holds the records with
``t - window_s < timestamp <= t``.  The circuit is open while the window holds
at least ``min_requests`` records and the retry ratio is strictly above the
budget; a ratio exactly on the budget keeps it closed.  Every change of state
is reported as a :class:`CircuitTransition`.

Records are processed in ``(timestamp, service)`` order regardless of input
order, statuses are sorted by service and transitions by timestamp then
service, so the output is deterministic.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BudgetStatus",
    "CircuitTransition",
    "RetryBudgetReport",
    "RetryRecord",
    "ServiceBudget",
    "evaluate_retry_budgets",
    "parse_record",
]

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _check_service(value: object) -> str:
    if not isinstance(value, str) or not _SERVICE_RE.fullmatch(value):
        raise ValueError(f"service must be a non-empty name of letters, digits, '.', '_' or '-', got {value!r}")
    return value


def _check_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget of one service over a sliding window."""

    service: str
    max_retry_ratio: float
    window_s: int
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be between 0 and 1, got {ratio!r}")
        _check_int(self.window_s, "window_s", 1)
        _check_int(self.min_requests, "min_requests", 1)


@dataclass(frozen=True)
class RetryRecord:
    """One request observed for a service."""

    service: str
    timestamp: int
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int(self.timestamp, "timestamp", 0)
        if not isinstance(self.retry, bool):
            raise ValueError(f"retry must be a bool, got {self.retry!r}")


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state for a service at ``timestamp``."""

    service: str
    timestamp: int
    state: str  # "open" or "closed"
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class BudgetStatus:
    """Window totals and circuit state of a service at the report's ``as_of``."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    circuit_open: bool


@dataclass(frozen=True)
class RetryBudgetReport:
    """Result of :func:`evaluate_retry_budgets`."""

    as_of: int
    statuses: tuple[BudgetStatus, ...]
    transitions: tuple[CircuitTransition, ...]


def parse_record(raw: object) -> RetryRecord:
    """Validate a mapping with exactly ``service``, ``timestamp`` and ``retry``."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"record must be a mapping, got {raw!r}")
    keys = set(raw)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        unknown = sorted(map(repr, keys - _RECORD_KEYS))
        raise ValueError(f"record has missing keys {missing} or unknown keys {unknown}")
    return RetryRecord(service=raw["service"], timestamp=raw["timestamp"], retry=raw["retry"])


def _index_budgets(budgets: Iterable[ServiceBudget]) -> dict[str, ServiceBudget]:
    indexed: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise ValueError(f"budget must be a ServiceBudget, got {budget!r}")
        if budget.service in indexed:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        indexed[budget.service] = budget
    return indexed


class _Window:
    """Sliding window of one service's records and its circuit state."""

    def __init__(self, budget: ServiceBudget) -> None:
        self.budget = budget
        self.entries: deque[RetryRecord] = deque()
        self.retries = 0
        self.circuit_open = False

    def add(self, record: RetryRecord) -> None:
        self.entries.append(record)
        self.retries += record.retry

    def advance(self, now: int) -> None:
        cutoff = now - self.budget.window_s
        while self.entries and self.entries[0].timestamp <= cutoff:
            self.retries -= self.entries.popleft().retry

    @property
    def ratio(self) -> float:
        return self.retries / len(self.entries) if self.entries else 0.0

    def evaluate(self, now: int) -> CircuitTransition | None:
        self.advance(now)
        should_open = len(self.entries) >= self.budget.min_requests and self.ratio > self.budget.max_retry_ratio
        if should_open == self.circuit_open:
            return None
        self.circuit_open = should_open
        return CircuitTransition(
            service=self.budget.service,
            timestamp=now,
            state="open" if should_open else "closed",
            requests=len(self.entries),
            retries=self.retries,
            retry_ratio=self.ratio,
        )


def evaluate_retry_budgets(
    records: Iterable[RetryRecord | Mapping[str, object]],
    budgets: Iterable[ServiceBudget],
    as_of: int | None = None,
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` and report circuit transitions.

    ``as_of`` defaults to the latest record timestamp (``0`` without records)
    and must not precede any record.  Every record's service needs a budget.
    """
    indexed = _index_budgets(budgets)
    parsed = [r if isinstance(r, RetryRecord) else parse_record(r) for r in records]
    for record in parsed:
        if record.service not in indexed:
            raise ValueError(f"no budget for service {record.service!r}")
    parsed.sort(key=lambda r: (r.timestamp, r.service))

    latest = parsed[-1].timestamp if parsed else 0
    if as_of is None:
        as_of = latest
    _check_int(as_of, "as_of", latest)

    windows = {service: _Window(budget) for service, budget in indexed.items()}
    transitions: list[CircuitTransition] = []
    for index, record in enumerate(parsed):
        window = windows[record.service]
        window.add(record)
        following = parsed[index + 1] if index + 1 < len(parsed) else None
        if following is not None and (following.timestamp, following.service) == (record.timestamp, record.service):
            continue  # evaluate once all records of this instant are in
        transition = window.evaluate(record.timestamp)
        if transition is not None:
            transitions.append(transition)

    statuses = []
    for service in sorted(windows):
        window = windows[service]
        transition = window.evaluate(as_of)
        if transition is not None:
            transitions.append(transition)
        statuses.append(
            BudgetStatus(
                service=service,
                requests=len(window.entries),
                retries=window.retries,
                retry_ratio=window.ratio,
                max_retry_ratio=window.budget.max_retry_ratio,
                circuit_open=window.circuit_open,
            )
        )
    transitions.sort(key=lambda t: (t.timestamp, t.service))
    return RetryBudgetReport(as_of=as_of, statuses=tuple(statuses), transitions=tuple(transitions))
