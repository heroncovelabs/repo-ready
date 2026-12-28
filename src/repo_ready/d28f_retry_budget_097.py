"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each service gets a :class:`ServiceBudget`: the highest tolerated ratio of
retries to total requests, and the minimum number of requests in the window
before the ratio is trusted.  :class:`RequestRecord` entries are replayed in a
stable order (timestamp, then service, then input position) against a sliding
window covering ``(t - window_s, t]``.

* :func:`evaluate_budgets` reports a :class:`ServiceStatus` snapshot for every
  budgeted service at a given instant.
* :func:`replay_transitions` reports every :class:`CircuitTransition`: the
  circuit opens when the window holds at least ``min_requests`` requests and
  the retry ratio strictly exceeds ``max_retry_ratio``, and closes again as
  soon as that is no longer true.

Raw mappings (for example decoded JSON) are converted with
:func:`parse_records`.  Every malformed value raises :class:`RetryBudgetError`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum


class RetryBudgetError(ValueError):
    """Raised for malformed budgets, records or window parameters."""


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"


def _require_service(value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise RetryBudgetError("service must be a non-empty string")


def _require_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryBudgetError(f"{name} must be a number")
    if not math.isfinite(value):
        raise RetryBudgetError(f"{name} must be finite")
    return float(value)


def _require_window(window_s: object) -> float:
    window = _require_finite("window_s", window_s)
    if window <= 0:
        raise RetryBudgetError("window_s must be positive")
    return window


@dataclass(frozen=True)
class ServiceBudget:
    """Error budget for one service."""

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _require_service(self.service)
        ratio = _require_finite("max_retry_ratio", self.max_retry_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise RetryBudgetError("max_retry_ratio must be between 0 and 1")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise RetryBudgetError("min_requests must be an integer")
        if self.min_requests < 1:
            raise RetryBudgetError("min_requests must be at least 1")

    def is_exceeded(self, requests: int, retries: int) -> bool:
        """Return whether ``retries`` out of ``requests`` breaches the budget."""
        return requests >= self.min_requests and retries / requests > self.max_retry_ratio


@dataclass(frozen=True)
class RequestRecord:
    """One request to a service; ``is_retry`` marks it as a retry attempt."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _require_service(self.service)
        _require_finite("timestamp", self.timestamp)
        if not isinstance(self.is_retry, bool):
            raise RetryBudgetError("is_retry must be a boolean")


@dataclass(frozen=True)
class ServiceStatus:
    """Window totals and circuit state for one service at one instant."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    state: CircuitState


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state caused by the record at ``timestamp``."""

    service: str
    timestamp: float
    state: CircuitState
    requests: int
    retries: int
    retry_ratio: float


def _ratio(requests: int, retries: int) -> float:
    return retries / requests if requests else 0.0


def parse_records(raw_records: Iterable[Mapping[str, object]]) -> tuple[RequestRecord, ...]:
    """Build records from mappings with ``service``, ``timestamp`` and ``is_retry`` keys."""
    records = []
    for index, raw in enumerate(raw_records):
        if not isinstance(raw, Mapping):
            raise RetryBudgetError(f"record {index} must be a mapping")
        missing = sorted({"service", "timestamp", "is_retry"} - raw.keys())
        if missing:
            raise RetryBudgetError(f"record {index} is missing {', '.join(missing)}")
        try:
            records.append(
                RequestRecord(
                    service=raw["service"],
                    timestamp=raw["timestamp"],
                    is_retry=raw["is_retry"],
                )
            )
        except RetryBudgetError as exc:
            raise RetryBudgetError(f"record {index}: {exc}") from None
    return tuple(records)


def _index_budgets(budgets: Iterable[ServiceBudget]) -> dict[str, ServiceBudget]:
    indexed: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise RetryBudgetError("budgets must be ServiceBudget instances")
        if budget.service in indexed:
            raise RetryBudgetError(f"duplicate budget for service {budget.service!r}")
        indexed[budget.service] = budget
    return indexed


def _ordered_records(
    records: Iterable[RequestRecord], budgets: Mapping[str, ServiceBudget]
) -> list[RequestRecord]:
    indexed = []
    for position, record in enumerate(records):
        if not isinstance(record, RequestRecord):
            raise RetryBudgetError("records must be RequestRecord instances")
        if record.service not in budgets:
            raise RetryBudgetError(f"no budget for service {record.service!r}")
        indexed.append((record.timestamp, record.service, position, record))
    indexed.sort(key=lambda item: item[:3])
    return [item[3] for item in indexed]


def evaluate_budgets(
    records: Iterable[RequestRecord],
    budgets: Iterable[ServiceBudget],
    *,
    window_s: float,
    now: float,
) -> tuple[ServiceStatus, ...]:
    """Return one status per budgeted service, sorted by service name.

    Only records with ``now - window_s < timestamp <= now`` are counted.
    """
    window = _require_window(window_s)
    at = _require_finite("now", now)
    indexed = _index_budgets(budgets)
    counts = {service: [0, 0] for service in indexed}
    for record in _ordered_records(records, indexed):
        if at - window < record.timestamp <= at:
            totals = counts[record.service]
            totals[0] += 1
            totals[1] += record.is_retry
    statuses = []
    for service in sorted(indexed):
        requests, retries = counts[service]
        exceeded = indexed[service].is_exceeded(requests, retries)
        statuses.append(
            ServiceStatus(
                service=service,
                requests=requests,
                retries=retries,
                retry_ratio=_ratio(requests, retries),
                state=CircuitState.OPEN if exceeded else CircuitState.CLOSED,
            )
        )
    return tuple(statuses)


def replay_transitions(
    records: Iterable[RequestRecord],
    budgets: Iterable[ServiceBudget],
    *,
    window_s: float,
) -> tuple[CircuitTransition, ...]:
    """Replay records in order and return every circuit state change.

    All circuits start closed.  After each record its service's window is
    trimmed to ``(timestamp - window_s, timestamp]`` and the budget re-checked.
    """
    window = _require_window(window_s)
    indexed = _index_budgets(budgets)
    windows: dict[str, deque[RequestRecord]] = {service: deque() for service in indexed}
    states = dict.fromkeys(indexed, CircuitState.CLOSED)
    transitions = []
    for record in _ordered_records(records, indexed):
        recent = windows[record.service]
        recent.append(record)
        while recent[0].timestamp <= record.timestamp - window:
            recent.popleft()
        requests = len(recent)
        retries = sum(entry.is_retry for entry in recent)
        exceeded = indexed[record.service].is_exceeded(requests, retries)
        state = CircuitState.OPEN if exceeded else CircuitState.CLOSED
        if state is not states[record.service]:
            states[record.service] = state
            transitions.append(
                CircuitTransition(
                    service=record.service,
                    timestamp=record.timestamp,
                    state=state,
                    requests=requests,
                    retries=retries,
                    retry_ratio=_ratio(requests, retries),
                )
            )
    return tuple(transitions)
