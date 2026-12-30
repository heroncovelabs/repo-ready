"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library (variant d30a-227).  :func:`evaluate_retry_budgets`
replays request records against one :class:`RetryBudget` per service and
reports deterministic circuit transitions.

A record is a :class:`RequestRecord` or a mapping with exactly these keys:

- ``service``: service name, matching ``[A-Za-z0-9][A-Za-z0-9._-]*``;
- ``timestamp``: non-negative finite number of seconds (``int`` or ``float``);
- ``retry``: ``True`` if the request was a retry, ``False`` otherwise.

For every service the window covers the half-open interval
``(t - window_s, t]`` ending at the timestamp ``t`` of its latest record.
Records sharing a service and timestamp are applied together, so the result
does not depend on input order.  After each such batch the circuit is:

- ``open`` when the window holds at least ``min_requests`` requests and the
  retry ratio (retries / requests) is strictly above ``max_retry_ratio``;
- ``closed`` otherwise.

Only changes of state are reported, ordered by timestamp then service.
"""

from __future__ import annotations

import math
import re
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
    "ServiceState",
    "evaluate_retry_budgets",
    "parse_record",
]

OPEN = "open"
CLOSED = "closed"

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _check_service(value: object) -> str:
    if not isinstance(value, str) or not _SERVICE_RE.fullmatch(value):
        raise ValueError(f"service must be a name like 'api-v1', got {value!r}")
    return value


def _check_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value!r}")
    return value


def _check_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"timestamp must be finite and >= 0, got {value!r}")
    return value


@dataclass(frozen=True)
class RetryBudget:
    """Error budget for one service; validated on construction."""

    service: str
    max_retry_ratio: float
    window_s: int
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not 0 <= ratio < 1:
            raise ValueError(f"max_retry_ratio must be in [0, 1), got {ratio!r}")
        _check_int(self.window_s, "window_s", 1)
        _check_int(self.min_requests, "min_requests", 1)


@dataclass(frozen=True)
class RequestRecord:
    """One observed request; validated on construction."""

    service: str
    timestamp: float
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_timestamp(self.timestamp)
        if not isinstance(self.retry, bool):
            raise ValueError(f"retry must be a bool, got {self.retry!r}")


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state, with the window that caused it."""

    service: str
    timestamp: float
    state: str
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceState:
    """Circuit state and window of a service after its latest record."""

    service: str
    state: str
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions in replay order and final states sorted by service."""

    transitions: tuple[CircuitTransition, ...]
    states: tuple[ServiceState, ...]


def parse_record(record: RequestRecord | Mapping[str, object]) -> RequestRecord:
    """Return ``record`` as a :class:`RequestRecord`, raising ``ValueError`` if malformed."""
    if isinstance(record, RequestRecord):
        return record
    if not isinstance(record, Mapping):
        raise ValueError(f"record must be a mapping, got {record!r}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        unknown = sorted(map(repr, keys - _RECORD_KEYS))
        raise ValueError(f"record has missing keys {missing} or unknown keys {unknown}")
    return RequestRecord(
        service=record["service"],  # type: ignore[arg-type]
        timestamp=record["timestamp"],  # type: ignore[arg-type]
        retry=record["retry"],  # type: ignore[arg-type]
    )


def _index_budgets(budgets: Iterable[RetryBudget]) -> dict[str, RetryBudget]:
    indexed: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise ValueError(f"budget must be a RetryBudget, got {budget!r}")
        if budget.service in indexed:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        indexed[budget.service] = budget
    return indexed


def _ratio(requests: int, retries: int) -> float:
    return retries / requests if requests else 0.0


def evaluate_retry_budgets(
    records: Iterable[RequestRecord | Mapping[str, object]],
    budgets: Iterable[RetryBudget],
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` and report circuit transitions.

    Raises ``ValueError`` for malformed records or budgets, duplicate budgets,
    and records of services without a budget.
    """
    by_service = _index_budgets(budgets)
    parsed = [parse_record(record) for record in records]
    for record in parsed:
        if record.service not in by_service:
            raise ValueError(f"no budget for service {record.service!r}")

    batches: dict[tuple[float, str], list[bool]] = {}
    for record in parsed:
        batches.setdefault((record.timestamp, record.service), []).append(record.retry)

    windows: dict[str, deque[tuple[float, bool]]] = {name: deque() for name in by_service}
    retries = dict.fromkeys(by_service, 0)
    states = dict.fromkeys(by_service, CLOSED)
    transitions: list[CircuitTransition] = []

    for (timestamp, service), flags in sorted(batches.items()):
        budget = by_service[service]
        window = windows[service]
        for flag in flags:
            window.append((timestamp, flag))
            retries[service] += flag
        while window[0][0] <= timestamp - budget.window_s:
            _, evicted_retry = window.popleft()
            retries[service] -= evicted_retry

        requests = len(window)
        ratio = _ratio(requests, retries[service])
        over_budget = requests >= budget.min_requests and ratio > budget.max_retry_ratio
        state = OPEN if over_budget else CLOSED
        if state != states[service]:
            states[service] = state
            transitions.append(
                CircuitTransition(service, timestamp, state, requests, retries[service], ratio)
            )

    final = tuple(
        ServiceState(
            service=name,
            state=states[name],
            requests=len(windows[name]),
            retries=retries[name],
            retry_ratio=_ratio(len(windows[name]), retries[name]),
        )
        for name in sorted(by_service)
    )
    return RetryBudgetReport(transitions=tuple(transitions), states=final)
