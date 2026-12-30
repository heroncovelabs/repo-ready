"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  :func:`evaluate_retry_budgets` replays request
records against one :class:`RetryBudget` per service and reports every
deterministic circuit transition plus the final state of each service.

Records are :class:`RequestRecord` instances or mappings with exactly:

- ``service``: the service name, matching ``[A-Za-z0-9][A-Za-z0-9._-]*``;
- ``timestamp``: whole seconds, a non-negative ``int``;
- ``retry``: ``True`` when the request was a retry, ``False`` otherwise.

For each record the service's window covers ``(timestamp - window_s,
timestamp]``.  The window is *over budget* when it holds at least
``min_requests`` requests and ``retries / requests > max_retry_ratio``
(compared exactly, without float rounding).  A ``closed`` circuit opens as
soon as its window is over budget; an ``open`` circuit closes at the first
record at least ``cooldown_s`` seconds after it opened whose window is no
longer over budget.

Records are replayed in ``(timestamp, service, retry)`` order, so the result
does not depend on input order.  Transitions are reported in replay order and
final states are sorted by service name.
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

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _check_service(value: object) -> str:
    if not isinstance(value, str) or not _SERVICE_RE.fullmatch(value):
        raise ValueError(f"service must be a non-empty name, got {value!r}")
    return value


def _check_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class RetryBudget:
    """Error budget for one service; validated on construction."""

    service: str
    max_retry_ratio: float
    window_s: int
    min_requests: int = 1
    cooldown_s: int = 0

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        _check_int(self.window_s, "window_s", 1)
        _check_int(self.min_requests, "min_requests", 1)
        _check_int(self.cooldown_s, "cooldown_s", 0)

    @property
    def exact_ratio(self) -> Fraction:
        """The budget ratio as written, e.g. ``0.1`` is exactly ``1/10``."""
        return Fraction(repr(self.max_retry_ratio))


@dataclass(frozen=True)
class RequestRecord:
    """One request observed for a service; validated on construction."""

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
    """A circuit changing state at ``timestamp`` with its window counts."""

    service: str
    timestamp: int
    from_state: str
    to_state: str
    requests: int
    retries: int
    ratio: float


@dataclass(frozen=True)
class ServiceState:
    """The state and window counts of a service after its last record."""

    service: str
    state: str
    requests: int
    retries: int
    ratio: float


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions in replay order and final states sorted by service."""

    transitions: tuple[CircuitTransition, ...]
    services: tuple[ServiceState, ...]


def parse_record(raw: RequestRecord | Mapping[str, object]) -> RequestRecord:
    """Return ``raw`` as a :class:`RequestRecord`, rejecting malformed input."""
    if isinstance(raw, RequestRecord):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"record must be a mapping, got {raw!r}")
    keys = set(raw)
    missing = sorted(_RECORD_KEYS - keys)
    if missing:
        raise ValueError(f"record is missing {', '.join(missing)}: {raw!r}")
    unknown = sorted(str(key) for key in keys - _RECORD_KEYS)
    if unknown:
        raise ValueError(f"record has unknown keys {', '.join(unknown)}: {raw!r}")
    return RequestRecord(
        service=raw["service"],  # type: ignore[arg-type]
        timestamp=raw["timestamp"],  # type: ignore[arg-type]
        retry=raw["retry"],  # type: ignore[arg-type]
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


def _ratio(retries: int, requests: int) -> float:
    return retries / requests if requests else 0.0


def evaluate_retry_budgets(
    records: Iterable[RequestRecord | Mapping[str, object]],
    budgets: Iterable[RetryBudget],
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` and report circuit transitions.

    Every record must belong to a service with a budget.  Services with a
    budget but no records are reported ``closed`` with an empty window.
    """
    indexed = _index_budgets(budgets)
    parsed = [parse_record(raw) for raw in records]
    for record in parsed:
        if record.service not in indexed:
            raise ValueError(f"no budget for service {record.service!r}")
    parsed.sort(key=lambda r: (r.timestamp, r.service, r.retry))

    windows: dict[str, deque[RequestRecord]] = {name: deque() for name in indexed}
    retries: dict[str, int] = dict.fromkeys(indexed, 0)
    states: dict[str, str] = dict.fromkeys(indexed, CLOSED)
    opened_at: dict[str, int] = {}
    transitions: list[CircuitTransition] = []

    for record in parsed:
        name = record.service
        budget = indexed[name]
        window = windows[name]
        window.append(record)
        retries[name] += record.retry
        while window[0].timestamp <= record.timestamp - budget.window_s:
            retries[name] -= window.popleft().retry

        requests = len(window)
        over_budget = (
            requests >= budget.min_requests
            and retries[name] > budget.exact_ratio * requests
        )
        if states[name] == CLOSED and over_budget:
            new_state = OPEN
            opened_at[name] = record.timestamp
        elif (
            states[name] == OPEN
            and not over_budget
            and record.timestamp - opened_at[name] >= budget.cooldown_s
        ):
            new_state = CLOSED
        else:
            continue
        transitions.append(
            CircuitTransition(
                service=name,
                timestamp=record.timestamp,
                from_state=states[name],
                to_state=new_state,
                requests=requests,
                retries=retries[name],
                ratio=_ratio(retries[name], requests),
            )
        )
        states[name] = new_state

    services = tuple(
        ServiceState(
            service=name,
            state=states[name],
            requests=len(windows[name]),
            retries=retries[name],
            ratio=_ratio(retries[name], len(windows[name])),
        )
        for name in sorted(indexed)
    )
    return RetryBudgetReport(transitions=tuple(transitions), services=services)
