"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  Each service has a :class:`RetryBudget`:

- ``window_s``: length of the sliding window in whole seconds;
- ``max_retry_ratio``: the largest tolerated share of retries in the window,
  between 0 and 1 inclusive;
- ``min_requests``: how many requests the window must hold before the
  circuit may open, so a single early retry does not trip it.

:func:`evaluate_retry_budgets` replays request records (mappings with
``service``, integer ``timestamp`` seconds and boolean ``is_retry``) in a
deterministic order: by timestamp, then service, with first attempts before
retries at the same instant.  A record at time ``t`` sees the window
``(t - window_s, t]``.  After each record the circuit of its service:

- opens when the window holds at least ``min_requests`` requests and the
  retry ratio exceeds ``max_retry_ratio``;
- closes again when the retry ratio is back within ``max_retry_ratio``.

Ratios are compared as exact fractions, so boundary values behave
predictably: a ratio equal to the budget never opens the circuit.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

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

CLOSED = "closed"
OPEN = "open"

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_RECORD_KEYS = frozenset({"service", "timestamp", "is_retry"})


def _check_service(service: object) -> str:
    if not isinstance(service, str) or not _SERVICE_RE.fullmatch(service):
        raise ValueError(f"invalid service name: {service!r}")
    return service


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class RetryBudget:
    """The retry error budget of one service."""

    service: str
    window_s: int
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("window_s", self.window_s, 1)
        _check_int("min_requests", self.min_requests, 1)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")


@dataclass(frozen=True)
class RequestRecord:
    """One request observed for a service at ``timestamp`` seconds."""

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
    """A circuit state change caused by the record at ``timestamp``."""

    service: str
    timestamp: int
    state: str
    requests: int
    retries: int

    @property
    def retry_ratio(self) -> float:
        return self.retries / self.requests


@dataclass(frozen=True)
class ServiceState:
    """The window and circuit of a service after the last record."""

    service: str
    state: str
    requests: int
    retries: int

    @property
    def retry_ratio(self) -> float:
        return self.retries / self.requests if self.requests else 0.0


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions in replay order and final states sorted by service."""

    transitions: tuple[CircuitTransition, ...]
    states: tuple[ServiceState, ...]


def parse_record(raw: Mapping[str, object]) -> RequestRecord:
    """Build a :class:`RequestRecord` from a mapping with exactly the record keys."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"record must be a mapping, got {type(raw).__name__}")
    keys = set(raw)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        unknown = sorted(map(repr, keys - _RECORD_KEYS))
        raise ValueError(f"malformed record: missing {missing}, unknown {unknown}")
    return RequestRecord(
        service=raw["service"],  # type: ignore[arg-type]
        timestamp=raw["timestamp"],  # type: ignore[arg-type]
        is_retry=raw["is_retry"],  # type: ignore[arg-type]
    )


def _index_budgets(budgets: Iterable[RetryBudget]) -> dict[str, RetryBudget]:
    by_service: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise ValueError(f"budget must be a RetryBudget, got {type(budget).__name__}")
        if budget.service in by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        by_service[budget.service] = budget
    return by_service


def evaluate_retry_budgets(
    records: Iterable[Mapping[str, object] | RequestRecord],
    budgets: Iterable[RetryBudget],
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` and report circuit transitions.

    Every record must belong to a budgeted service.  Services with a budget
    but no records are reported as closed with an empty window.
    """
    by_service = _index_budgets(budgets)
    parsed = [r if isinstance(r, RequestRecord) else parse_record(r) for r in records]
    for record in parsed:
        if record.service not in by_service:
            raise ValueError(f"no budget for service {record.service!r}")
    parsed.sort(key=lambda r: (r.timestamp, r.service, r.is_retry))

    # str() gives the shortest round-trip form, so 0.1 becomes exactly 1/10.
    limits = {s: Fraction(str(b.max_retry_ratio)) for s, b in by_service.items()}
    windows: dict[str, deque[RequestRecord]] = {s: deque() for s in by_service}
    retries: dict[str, int] = dict.fromkeys(by_service, 0)
    states: dict[str, str] = dict.fromkeys(by_service, CLOSED)
    transitions: list[CircuitTransition] = []

    for record in parsed:
        service = record.service
        budget = by_service[service]
        window = windows[service]
        window.append(record)
        retries[service] += record.is_retry
        while window[0].timestamp <= record.timestamp - budget.window_s:
            retries[service] -= window.popleft().is_retry

        over_budget = Fraction(retries[service], len(window)) > limits[service]
        if states[service] == CLOSED and over_budget and len(window) >= budget.min_requests:
            new_state = OPEN
        elif states[service] == OPEN and not over_budget:
            new_state = CLOSED
        else:
            continue
        states[service] = new_state
        transitions.append(
            CircuitTransition(
                service=service,
                timestamp=record.timestamp,
                state=new_state,
                requests=len(window),
                retries=retries[service],
            )
        )

    final = tuple(
        ServiceState(
            service=service,
            state=states[service],
            requests=len(windows[service]),
            retries=retries[service],
        )
        for service in sorted(by_service)
    )
    return RetryBudgetReport(transitions=tuple(transitions), states=final)
