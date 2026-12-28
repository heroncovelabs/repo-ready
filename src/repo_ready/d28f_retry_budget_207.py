"""Track sliding-window retry ratios against per-service retry budgets.

Pure standard library.  Each service has a :class:`RetryBudget`: the highest
share of requests that may be retries (``max_retry_ratio``) over a sliding
window of ``window_s`` seconds, the minimum number of requests in the window
before the ratio is trusted (``min_requests``), and how long a tripped
circuit stays open before it may close again (``cooldown_s``).

:func:`evaluate_retry_budgets` replays :class:`RequestRecord` values in
deterministic order (timestamp, then service, then first attempts before
retries) and, for every record, recomputes the ratio over the requests whose
timestamp lies in ``(timestamp - window_s, timestamp]``:

- a closed circuit opens when the window holds at least ``min_requests``
  requests and the retry ratio strictly exceeds ``max_retry_ratio``;
- an open circuit closes on the first record at least ``cooldown_s`` seconds
  after it opened whose window is back within budget.

Every state change is reported as a :class:`CircuitTransition`; the final
state of each budgeted service is reported as a :class:`ServiceBudgetState`.
:func:`parse_records` builds records from plain mappings with ``service``,
``timestamp`` and optional ``retry`` keys.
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
    "ServiceBudgetState",
    "evaluate_retry_budgets",
    "parse_records",
]

CLOSED = "closed"
OPEN = "open"


def _require_service(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_number(value: object, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if value < 0 or (positive and value == 0):
        bound = "positive" if positive else "non-negative"
        raise ValueError(f"{field} must be {bound}, got {value!r}")
    return value


@dataclass(frozen=True)
class RetryBudget:
    """Retry budget of one service; validated on construction."""

    service: str
    max_retry_ratio: float
    window_s: float
    min_requests: int = 1
    cooldown_s: float = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "service", _require_service(self.service, "service"))
        ratio = _require_number(self.max_retry_ratio, "max_retry_ratio")
        if ratio > 1:
            raise ValueError(f"max_retry_ratio must be at most 1, got {ratio!r}")
        _require_number(self.window_s, "window_s", positive=True)
        if (
            isinstance(self.min_requests, bool)
            or not isinstance(self.min_requests, int)
            or self.min_requests < 1
        ):
            raise ValueError(f"min_requests must be a positive integer, got {self.min_requests!r}")
        _require_number(self.cooldown_s, "cooldown_s")


@dataclass(frozen=True)
class RequestRecord:
    """One request to ``service`` at ``timestamp`` seconds; ``retry`` marks a retry."""

    service: str
    timestamp: float
    retry: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "service", _require_service(self.service, "service"))
        _require_number(self.timestamp, "timestamp")
        if not isinstance(self.retry, bool):
            raise ValueError(f"retry must be a bool, got {self.retry!r}")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit of ``service`` moving to ``state`` at ``timestamp``."""

    service: str
    timestamp: float
    state: str
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceBudgetState:
    """Final window and circuit state of one budgeted service."""

    service: str
    state: str
    requests: int
    retries: int
    retry_ratio: float
    opened_at: float | None


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions in replay order and final states ordered by service."""

    transitions: tuple[CircuitTransition, ...]
    services: tuple[ServiceBudgetState, ...]


def parse_records(items: Iterable[Mapping[str, object]]) -> list[RequestRecord]:
    """Build records from mappings with ``service``, ``timestamp`` and ``retry``.

    ``retry`` defaults to ``False``.  Raises :class:`ValueError` for an item
    that is not a mapping or holds a missing or malformed field.
    """
    records = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError(f"record must be a mapping, got {item!r}")
        if "service" not in item or "timestamp" not in item:
            raise ValueError(f"record needs service and timestamp: {dict(item)!r}")
        records.append(
            RequestRecord(
                service=item["service"],  # type: ignore[arg-type]
                timestamp=item["timestamp"],  # type: ignore[arg-type]
                retry=item.get("retry", False),  # type: ignore[arg-type]
            )
        )
    return records


class _Tracker:
    def __init__(self, budget: RetryBudget) -> None:
        self.budget = budget
        self.window: deque[RequestRecord] = deque()
        self.retries = 0
        self.state = CLOSED
        self.opened_at: float | None = None

    def add(self, record: RequestRecord) -> None:
        self.window.append(record)
        self.retries += record.retry
        horizon = record.timestamp - self.budget.window_s
        while self.window[0].timestamp <= horizon:
            self.retries -= self.window.popleft().retry

    @property
    def ratio(self) -> float:
        return self.retries / len(self.window) if self.window else 0.0

    def over_budget(self) -> bool:
        return (
            len(self.window) >= self.budget.min_requests
            and self.ratio > self.budget.max_retry_ratio
        )

    def cooled_down(self, now: float) -> bool:
        return self.opened_at is not None and now - self.opened_at >= self.budget.cooldown_s


def evaluate_retry_budgets(
    records: Iterable[RequestRecord], budgets: Iterable[RetryBudget]
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` and report circuit transitions.

    The result does not depend on the input order of ``records`` or
    ``budgets``.  Raises :class:`ValueError` for duplicate budgets, for a
    record of a service without a budget, or for a value of the wrong type.
    """
    trackers: dict[str, _Tracker] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise ValueError(f"budget must be a RetryBudget, got {budget!r}")
        if budget.service in trackers:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        trackers[budget.service] = _Tracker(budget)

    ordered = list(records)
    for record in ordered:
        if not isinstance(record, RequestRecord):
            raise ValueError(f"record must be a RequestRecord, got {record!r}")
        if record.service not in trackers:
            raise ValueError(f"no retry budget for service {record.service!r}")
    ordered.sort(key=lambda r: (r.timestamp, r.service, r.retry))

    transitions = []
    for record in ordered:
        tracker = trackers[record.service]
        tracker.add(record)
        over = tracker.over_budget()
        if tracker.state == CLOSED and over:
            tracker.state, tracker.opened_at = OPEN, record.timestamp
        elif tracker.state == OPEN and not over and tracker.cooled_down(record.timestamp):
            tracker.state, tracker.opened_at = CLOSED, None
        else:
            continue
        transitions.append(
            CircuitTransition(
                service=record.service,
                timestamp=record.timestamp,
                state=tracker.state,
                requests=len(tracker.window),
                retries=tracker.retries,
                retry_ratio=tracker.ratio,
            )
        )

    services = tuple(
        ServiceBudgetState(
            service=service,
            state=tracker.state,
            requests=len(tracker.window),
            retries=tracker.retries,
            retry_ratio=tracker.ratio,
            opened_at=tracker.opened_at,
        )
        for service, tracker in sorted(trackers.items())
    )
    return RetryBudgetReport(transitions=tuple(transitions), services=services)
