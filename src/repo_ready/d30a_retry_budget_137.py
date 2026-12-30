"""Retry budget: sliding-window retry ratios against per-service error budgets.

Each service has a :class:`RetryBudget` giving the maximum share of requests
that may be retries (``max_retry_ratio``) within a trailing window of
``window_s`` seconds.  :func:`evaluate_retry_budgets` replays request records
in a deterministic order (timestamp, then input position) and keeps, per
service, the records whose timestamp ``t`` satisfies ``now - window_s < t <=
now``, where ``now`` is the timestamp of the record being processed.

After every record the service circuit is evaluated: it is open exactly when
the window holds at least ``min_requests`` requests and the retry ratio is
strictly greater than ``max_retry_ratio``.  Every change of state is reported
as a :class:`CircuitTransition`.  Ratios are compared exactly against the
decimal value of ``max_retry_ratio`` (using :class:`fractions.Fraction`) so
float rounding never flips a decision: 3 retries in 10 requests is within a
``0.3`` budget.

Records may be :class:`RequestRecord` instances or mappings with exactly the
keys ``service``, ``timestamp`` and ``retry``.  Malformed input raises
``TypeError`` (wrong type) or ``ValueError`` (out-of-range or unknown value).
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

STATE_CLOSED = "closed"
STATE_OPEN = "open"

MAX_SERVICE_LENGTH = 64

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _check_service(service: object, field: str = "service") -> str:
    if not isinstance(service, str):
        raise TypeError(f"{field} must be a string")
    if len(service) > MAX_SERVICE_LENGTH or not _SERVICE_RE.fullmatch(service):
        raise ValueError(
            f"{field} must be 1-{MAX_SERVICE_LENGTH} characters of letters, digits, "
            "'.', '_' or '-' starting with a letter or digit"
        )
    return service


def _check_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{field} must be finite")
    return value


def _check_positive_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if value < 1:
        raise ValueError(f"{field} must be at least 1")
    return value


@dataclass(frozen=True)
class RetryBudget:
    """Error budget for one service."""

    service: str
    max_retry_ratio: float
    window_s: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = _check_number(self.max_retry_ratio, "max_retry_ratio")
        if not 0 <= ratio <= 1:
            raise ValueError("max_retry_ratio must be between 0 and 1")
        if _check_number(self.window_s, "window_s") <= 0:
            raise ValueError("window_s must be greater than 0")
        _check_positive_int(self.min_requests, "min_requests")


@dataclass(frozen=True)
class RequestRecord:
    """One request observed for a service; ``retry`` marks a retried attempt."""

    service: str
    timestamp: float
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        if _check_number(self.timestamp, "timestamp") < 0:
            raise ValueError("timestamp must not be negative")
        if not isinstance(self.retry, bool):
            raise TypeError("retry must be a boolean")


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state caused by the record at ``timestamp``."""

    service: str
    timestamp: float
    state: str
    requests: int
    retries: int
    ratio: float


@dataclass(frozen=True)
class ServiceStatus:
    """Window contents and circuit state after a service's last record."""

    service: str
    requests: int
    retries: int
    ratio: float
    state: str


@dataclass(frozen=True)
class RetryBudgetReport:
    """Per-service statuses (sorted by service) and transitions in replay order."""

    statuses: tuple[ServiceStatus, ...]
    transitions: tuple[CircuitTransition, ...]

    @property
    def open_services(self) -> tuple[str, ...]:
        return tuple(s.service for s in self.statuses if s.state == STATE_OPEN)


def parse_record(raw: object) -> RequestRecord:
    """Build a :class:`RequestRecord` from a mapping with exactly the record keys."""
    if not isinstance(raw, Mapping):
        raise TypeError("record must be a mapping")
    keys = set(raw)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(str(k) for k in keys - _RECORD_KEYS)
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if extra:
            details.append("unexpected " + ", ".join(extra))
        raise ValueError("record keys invalid: " + "; ".join(details))
    return RequestRecord(
        service=raw["service"], timestamp=raw["timestamp"], retry=raw["retry"]
    )


def _ratio(retries: int, requests: int) -> float:
    return retries / requests if requests else 0.0


def evaluate_retry_budgets(
    records: Iterable[RequestRecord | Mapping[str, object]],
    budgets: Iterable[RetryBudget],
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` and report circuit transitions.

    Raises ``ValueError`` for duplicate budgets or records of a service with
    no budget, and ``TypeError``/``ValueError`` for malformed records; error
    messages name the record position.
    """
    budget_map: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise TypeError("budgets must be RetryBudget instances")
        if budget.service in budget_map:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        budget_map[budget.service] = budget

    parsed: list[RequestRecord] = []
    for index, raw in enumerate(records):
        try:
            record = raw if isinstance(raw, RequestRecord) else parse_record(raw)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
        if record.service not in budget_map:
            raise ValueError(f"record {index}: no budget for service {record.service!r}")
        parsed.append(record)
    # list.sort() is stable, so equal timestamps keep their input order.
    parsed.sort(key=lambda r: r.timestamp)

    windows: dict[str, deque[RequestRecord]] = {name: deque() for name in budget_map}
    retries: dict[str, int] = dict.fromkeys(budget_map, 0)
    states: dict[str, str] = dict.fromkeys(budget_map, STATE_CLOSED)
    transitions: list[CircuitTransition] = []

    for record in parsed:
        name = record.service
        budget = budget_map[name]
        window = windows[name]
        window.append(record)
        if record.retry:
            retries[name] += 1
        cutoff = record.timestamp - budget.window_s
        while window[0].timestamp <= cutoff:
            if window.popleft().retry:
                retries[name] -= 1

        requests = len(window)
        exceeded = requests >= budget.min_requests and Fraction(
            retries[name], requests
        ) > Fraction(str(budget.max_retry_ratio))
        state = STATE_OPEN if exceeded else STATE_CLOSED
        if state != states[name]:
            states[name] = state
            transitions.append(
                CircuitTransition(
                    service=name,
                    timestamp=record.timestamp,
                    state=state,
                    requests=requests,
                    retries=retries[name],
                    ratio=_ratio(retries[name], requests),
                )
            )

    statuses = tuple(
        ServiceStatus(
            service=name,
            requests=len(windows[name]),
            retries=retries[name],
            ratio=_ratio(retries[name], len(windows[name])),
            state=states[name],
        )
        for name in sorted(budget_map)
    )
    return RetryBudgetReport(statuses=statuses, transitions=tuple(transitions))
