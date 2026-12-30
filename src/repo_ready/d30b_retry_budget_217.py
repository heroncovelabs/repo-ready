"""Retry budget (variant d30b-217): sliding-window retry ratios per service.

Each service has a :class:`RetryBudget` that bounds the share of retries
among the requests seen in a sliding time window.  :func:`evaluate_retry_budgets`
replays :class:`RequestRecord` events and drives a per-service circuit:

* ``closed`` -> ``open`` when the window holds at least ``min_requests``
  requests and the retry ratio is strictly above ``max_retry_ratio``;
* ``open`` -> ``closed`` on the first request at least ``cooldown_s`` seconds
  after opening whose window ratio is back within budget.

The window at time ``t`` covers timestamps in ``(t - window_s, t]``.  Records
are processed in ``(timestamp, service, is_retry)`` order, so the result does
not depend on input order.  Ratios are compared with exact fractions to keep
boundary decisions deterministic.  Circuits only change state on traffic.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

CircuitState = Literal["closed", "open"]

_SERVICE_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _check_service(service: object) -> None:
    if not isinstance(service, str):
        raise TypeError("service must be a string")
    if not _SERVICE_RE.fullmatch(service):
        raise ValueError("service must match [a-z0-9][a-z0-9._-]{0,63}")


def _check_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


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
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError("max_retry_ratio must be a number")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError("max_retry_ratio must be within [0, 1]")
        _check_int("min_requests", self.min_requests, 1)
        _check_int("cooldown_s", self.cooldown_s, 0)


@dataclass(frozen=True)
class RequestRecord:
    """One observed request; ``is_retry`` marks a retried attempt."""

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change triggered by the record at ``timestamp``."""

    service: str
    timestamp: int
    from_state: CircuitState
    to_state: CircuitState
    requests: int
    retries: int


@dataclass(frozen=True)
class ServiceStatus:
    """Final circuit state and window counts as of the service's last record."""

    service: str
    state: CircuitState
    requests: int
    retries: int
    opened_at: int | None

    @property
    def retry_ratio(self) -> float:
        return self.retries / self.requests if self.requests else 0.0


@dataclass(frozen=True)
class RetryBudgetReport:
    """Statuses sorted by service and transitions in processing order."""

    statuses: tuple[ServiceStatus, ...]
    transitions: tuple[CircuitTransition, ...]

    @property
    def open_services(self) -> tuple[str, ...]:
        return tuple(s.service for s in self.statuses if s.state == "open")


def parse_record(raw: Mapping[str, Any]) -> RequestRecord:
    """Build a :class:`RequestRecord` from a mapping with exactly the keys
    ``service``, ``timestamp`` and ``retry``.

    Raises ``TypeError`` for non-mapping input or wrongly typed values and
    ``ValueError`` for missing/unknown keys or out-of-range values.
    """
    if not isinstance(raw, Mapping):
        raise TypeError("record must be a mapping")
    keys = set(raw)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        unknown = sorted(keys - _RECORD_KEYS, key=str)
        raise ValueError(f"record keys invalid: missing={missing} unknown={unknown}")
    return RequestRecord(raw["service"], raw["timestamp"], raw["retry"])


def evaluate_retry_budgets(
    records: Iterable[RequestRecord], budgets: Iterable[RetryBudget]
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` and report circuit outcomes.

    Every budgeted service gets a status, including services without traffic.
    Raises ``ValueError`` for duplicate budgets or records of unbudgeted
    services, and ``TypeError`` for items of the wrong type.
    """
    budget_map: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise TypeError("budgets must contain RetryBudget items")
        if budget.service in budget_map:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        budget_map[budget.service] = budget

    ordered = list(records)
    for record in ordered:
        if not isinstance(record, RequestRecord):
            raise TypeError("records must contain RequestRecord items")
        if record.service not in budget_map:
            raise ValueError(f"no budget for service {record.service!r}")
    ordered.sort(key=lambda r: (r.timestamp, r.service, r.is_retry))

    limits = {name: Fraction(str(b.max_retry_ratio)) for name, b in budget_map.items()}
    windows: dict[str, deque[RequestRecord]] = {name: deque() for name in budget_map}
    retries = dict.fromkeys(budget_map, 0)
    states: dict[str, CircuitState] = dict.fromkeys(budget_map, "closed")
    opened_at: dict[str, int | None] = dict.fromkeys(budget_map)
    transitions: list[CircuitTransition] = []

    for record in ordered:
        name = record.service
        budget = budget_map[name]
        window = windows[name]
        horizon = record.timestamp - budget.window_s
        while window and window[0].timestamp <= horizon:
            retries[name] -= window.popleft().is_retry
        window.append(record)
        retries[name] += record.is_retry

        total = len(window)
        over_budget = Fraction(retries[name], total) > limits[name]
        state = states[name]
        if state == "closed" and total >= budget.min_requests and over_budget:
            new_state: CircuitState = "open"
            opened_at[name] = record.timestamp
        elif (
            state == "open"
            and record.timestamp - (opened_at[name] or 0) >= budget.cooldown_s
            and not over_budget
        ):
            new_state = "closed"
            opened_at[name] = None
        else:
            continue
        states[name] = new_state
        transitions.append(
            CircuitTransition(name, record.timestamp, state, new_state, total, retries[name])
        )

    statuses = tuple(
        ServiceStatus(name, states[name], len(windows[name]), retries[name], opened_at[name])
        for name in sorted(budget_map)
    )
    return RetryBudgetReport(statuses, tuple(transitions))
