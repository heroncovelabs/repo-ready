"""Retry budget tracking (variant d30a-147).

Tracks the ratio of retried requests to all requests per service over a
sliding time window and compares it with a per-service error budget.  When a
service's retry ratio exceeds its budget (and the window holds at least
``min_requests`` requests) its circuit opens; when the ratio falls back within
budget, or too few requests remain in the window, the circuit closes again.

The window ending at time ``t`` covers timestamps in ``(t - window_s, t]``.
Records are evaluated grouped by timestamp, and services are evaluated in
sorted name order at each timestamp, so the transitions produced never depend
on the order of the input records.  Ratios are compared exactly with
:class:`fractions.Fraction` to avoid floating-point boundary errors.

Error messages name the offending field but never echo its value.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, TypeVar

CircuitState = Literal["closed", "open"]
_T = TypeVar("_T")

_SERVICE_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,62}")
_RECORD_KEYS = frozenset({"timestamp", "service", "retry"})
_BUDGET_KEYS = frozenset({"service", "max_retry_ratio", "min_requests"})


@dataclass(frozen=True)
class ServiceBudget:
    """Error budget for one service: the highest tolerated retry ratio."""

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError("max_retry_ratio must be a number")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError("max_retry_ratio must be between 0 and 1")
        _check_int("min_requests", self.min_requests, minimum=1)


@dataclass(frozen=True)
class RequestRecord:
    """One request observed at ``timestamp`` (seconds); ``retry`` marks retries."""

    timestamp: int
    service: str
    retry: bool

    def __post_init__(self) -> None:
        _check_int("timestamp", self.timestamp, minimum=0)
        _check_service(self.service)
        if not isinstance(self.retry, bool):
            raise TypeError("retry must be a bool")


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state for ``service`` at ``timestamp``."""

    timestamp: int
    service: str
    state: CircuitState
    requests: int
    retries: int


@dataclass(frozen=True)
class ServiceStatus:
    """Window counts and circuit state for one service after evaluation."""

    service: str
    requests: int
    retries: int
    state: CircuitState

    @property
    def retry_ratio(self) -> float:
        """Fraction of windowed requests that were retries (0.0 when empty)."""
        return self.retries / self.requests if self.requests else 0.0


@dataclass(frozen=True)
class RetryBudgetReport:
    """Chronological transitions and final per-service status (sorted by name)."""

    transitions: tuple[CircuitTransition, ...]
    statuses: tuple[ServiceStatus, ...]


def parse_record(raw: Mapping[str, object]) -> RequestRecord:
    """Build a :class:`RequestRecord` from a mapping with exactly the record keys."""
    _check_keys("record", raw, _RECORD_KEYS, _RECORD_KEYS)
    return RequestRecord(
        timestamp=raw["timestamp"],  # type: ignore[arg-type]
        service=raw["service"],  # type: ignore[arg-type]
        retry=raw["retry"],  # type: ignore[arg-type]
    )


def parse_budget(raw: Mapping[str, object]) -> ServiceBudget:
    """Build a :class:`ServiceBudget`; ``min_requests`` is optional (default 1)."""
    _check_keys("budget", raw, _BUDGET_KEYS - {"min_requests"}, _BUDGET_KEYS)
    return ServiceBudget(
        service=raw["service"],  # type: ignore[arg-type]
        max_retry_ratio=raw["max_retry_ratio"],  # type: ignore[arg-type]
        min_requests=raw.get("min_requests", 1),  # type: ignore[arg-type]
    )


def evaluate_retry_budget(
    records: Iterable[RequestRecord | Mapping[str, object]],
    budgets: Iterable[ServiceBudget | Mapping[str, object]],
    window_s: int,
) -> RetryBudgetReport:
    """Replay ``records`` through a sliding window and report circuit changes.

    Every service in ``records`` must have a budget; budgets must be unique per
    service.  Raises ``TypeError`` or ``ValueError`` for malformed input.
    """
    _check_int("window_s", window_s, minimum=1)
    budget_by_service: dict[str, ServiceBudget] = {}
    for item in budgets:
        budget = item if isinstance(item, ServiceBudget) else _parse_mapping(item, parse_budget)
        if budget.service in budget_by_service:
            raise ValueError("duplicate budget for a service")
        budget_by_service[budget.service] = budget

    parsed: list[RequestRecord] = []
    for item in records:
        record = item if isinstance(item, RequestRecord) else _parse_mapping(item, parse_record)
        if record.service not in budget_by_service:
            raise ValueError("record service has no budget")
        parsed.append(record)
    parsed.sort(key=lambda r: (r.timestamp, r.service, r.retry))

    services = sorted(budget_by_service)
    windows: dict[str, deque[RequestRecord]] = {name: deque() for name in services}
    retries: dict[str, int] = dict.fromkeys(services, 0)
    states: dict[str, CircuitState] = dict.fromkeys(services, "closed")
    transitions: list[CircuitTransition] = []

    index = 0
    while index < len(parsed):
        now = parsed[index].timestamp
        while index < len(parsed) and parsed[index].timestamp == now:
            record = parsed[index]
            windows[record.service].append(record)
            retries[record.service] += record.retry
            index += 1
        for name in services:
            window = windows[name]
            while window and window[0].timestamp <= now - window_s:
                retries[name] -= window.popleft().retry
            state = _state_for(budget_by_service[name], len(window), retries[name])
            if state != states[name]:
                states[name] = state
                transitions.append(
                    CircuitTransition(now, name, state, len(window), retries[name])
                )

    statuses = tuple(
        ServiceStatus(name, len(windows[name]), retries[name], states[name])
        for name in services
    )
    return RetryBudgetReport(tuple(transitions), statuses)


def _state_for(budget: ServiceBudget, requests: int, retries: int) -> CircuitState:
    if requests < budget.min_requests:
        return "closed"
    if Fraction(retries, requests) > Fraction(budget.max_retry_ratio):
        return "open"
    return "closed"


def _parse_mapping(item: object, parser: Callable[[Mapping[str, object]], _T]) -> _T:
    if not isinstance(item, Mapping):
        raise TypeError("entry must be a mapping or dataclass instance")
    return parser(item)


def _check_keys(
    kind: str,
    raw: object,
    required: frozenset[str],
    allowed: frozenset[str],
) -> None:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{kind} must be a mapping")
    keys = set(raw)
    if not required <= keys:
        raise ValueError(f"{kind} is missing required fields")
    if not keys <= allowed:
        raise ValueError(f"{kind} has unknown fields")


def _check_service(value: object) -> None:
    if not isinstance(value, str):
        raise TypeError("service must be a string")
    if not _SERVICE_RE.fullmatch(value):
        raise ValueError("service name is malformed")


def _check_int(name: str, value: object, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
