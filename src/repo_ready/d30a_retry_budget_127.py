"""Track sliding-window retry ratios against per-service retry budgets.

Pure standard library (variant d30a-127).  :func:`evaluate_retry_budgets`
replays request records against one :class:`RetryBudget` per service and
reports every deterministic circuit transition.

A record is a :class:`RequestRecord` or a mapping with exactly the keys:

- ``service``: non-empty service name, surrounding whitespace is stripped;
- ``timestamp``: whole seconds, a non-negative ``int``;
- ``is_retry``: ``bool``, whether the request was a retry.

For each record the service's window is the half-open interval
``(timestamp - window_s, timestamp]``.  The circuit is ``open`` while the
window holds at least ``min_requests`` requests and its retry ratio
(retries / requests) exceeds ``max_retry_ratio``; otherwise it is ``closed``.
Circuits start closed and are re-evaluated after every record of their
service.

Records are replayed by timestamp, then service, with first attempts before
retries at the same instant, so the result does not depend on input order.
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
    "ServiceStatus",
    "evaluate_retry_budgets",
    "parse_record",
]

CLOSED = "closed"
OPEN = "open"

_RECORD_KEYS = frozenset({"service", "timestamp", "is_retry"})


def _check_service(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"service must be a non-empty string, got {value!r}")
    return value.strip()


def _check_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class RetryBudget:
    """Retry budget of one service; validated on construction."""

    service: str
    window_s: int
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "service", _check_service(self.service))
        _check_int(self.window_s, "window_s", 1)
        _check_int(self.min_requests, "min_requests", 1)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        object.__setattr__(self, "max_retry_ratio", float(ratio))


@dataclass(frozen=True)
class RequestRecord:
    """One request observed for a service; validated on construction."""

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "service", _check_service(self.service))
        _check_int(self.timestamp, "timestamp", 0)
        if not isinstance(self.is_retry, bool):
            raise ValueError(f"is_retry must be a bool, got {self.is_retry!r}")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit changing ``state`` at ``timestamp`` with its window counts."""

    service: str
    timestamp: int
    state: str
    retries: int
    requests: int
    ratio: float


@dataclass(frozen=True)
class ServiceStatus:
    """Final state of a service's circuit and window after the replay."""

    service: str
    state: str
    retries: int
    requests: int
    ratio: float


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions in replay order and one status per budget, by service."""

    transitions: tuple[CircuitTransition, ...]
    services: tuple[ServiceStatus, ...]


def parse_record(item: RequestRecord | Mapping[str, object]) -> RequestRecord:
    """Return ``item`` as a validated :class:`RequestRecord`.

    Raises :class:`ValueError` for a non-mapping, missing or unknown keys,
    or invalid field values.
    """
    if isinstance(item, RequestRecord):
        return item
    if not isinstance(item, Mapping):
        raise ValueError(f"record must be a mapping, got {item!r}")
    keys = set(item)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        unknown = sorted(map(repr, keys - _RECORD_KEYS))
        raise ValueError(f"malformed record {dict(item)!r}: missing {missing}, unknown {unknown}")
    return RequestRecord(
        service=item["service"],  # type: ignore[arg-type]
        timestamp=item["timestamp"],  # type: ignore[arg-type]
        is_retry=item["is_retry"],  # type: ignore[arg-type]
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


class _Window:
    """Sliding window of one service's requests."""

    def __init__(self, budget: RetryBudget) -> None:
        self.budget = budget
        self.entries: deque[RequestRecord] = deque()
        self.retries = 0
        self.state = CLOSED

    def add(self, record: RequestRecord) -> None:
        self.entries.append(record)
        self.retries += record.is_retry
        cutoff = record.timestamp - self.budget.window_s
        while self.entries[0].timestamp <= cutoff:
            self.retries -= self.entries.popleft().is_retry

    @property
    def ratio(self) -> float:
        return self.retries / len(self.entries) if self.entries else 0.0

    def evaluate(self) -> str:
        over = len(self.entries) >= self.budget.min_requests and self.ratio > self.budget.max_retry_ratio
        return OPEN if over else CLOSED


def evaluate_retry_budgets(
    records: Iterable[RequestRecord | Mapping[str, object]],
    budgets: Iterable[RetryBudget],
) -> RetryBudgetReport:
    """Replay ``records`` against ``budgets`` and report circuit transitions.

    Raises :class:`ValueError` for malformed records or budgets, duplicate
    budgets, or a record whose service has no budget.
    """
    windows = {name: _Window(budget) for name, budget in _index_budgets(budgets).items()}
    parsed = [parse_record(item) for item in records]
    for record in parsed:
        if record.service not in windows:
            raise ValueError(f"no retry budget for service {record.service!r}")

    transitions: list[CircuitTransition] = []
    for record in sorted(parsed, key=lambda r: (r.timestamp, r.service, r.is_retry)):
        window = windows[record.service]
        window.add(record)
        state = window.evaluate()
        if state != window.state:
            window.state = state
            transitions.append(
                CircuitTransition(
                    service=record.service,
                    timestamp=record.timestamp,
                    state=state,
                    retries=window.retries,
                    requests=len(window.entries),
                    ratio=window.ratio,
                )
            )

    services = tuple(
        ServiceStatus(
            service=name,
            state=window.state,
            retries=window.retries,
            requests=len(window.entries),
            ratio=window.ratio,
        )
        for name, window in sorted(windows.items())
    )
    return RetryBudgetReport(transitions=tuple(transitions), services=services)
