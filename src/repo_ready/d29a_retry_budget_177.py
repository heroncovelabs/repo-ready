"""Sliding-window retry budget tracking with deterministic circuit transitions.

Each service gets a :class:`ServiceBudget` that caps the share of retried
requests (``max_retry_ratio``) inside a sliding window of ``window_seconds``.
:class:`RetryBudgetTracker` consumes :class:`RetryRecord` events and opens a
per-service circuit as soon as the retry ratio of the window is strictly above
the budget (and at least ``min_requests`` requests are in the window).  The
circuit stays open for ``cooldown_seconds`` and then closes, clearing the
window so that the service starts with a fresh budget.

Time is always supplied by the caller (no clock is read), so identical input
sequences always produce identical state.  Timestamps per service must be
non-decreasing.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BudgetStatus",
    "RetryBudgetTracker",
    "RetryRecord",
    "ServiceBudget",
]

_RECORD_KEYS = frozenset({"service", "timestamp", "is_retry"})


def _check_service(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("service must be a non-empty string")
    return value


def _check_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_timestamp(name: str, value: object) -> float:
    number = _check_real(name, value)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


@dataclass(frozen=True)
class RetryRecord:
    """One request observed for ``service`` at ``timestamp``."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_timestamp("timestamp", self.timestamp)
        if not isinstance(self.is_retry, bool):
            raise ValueError("is_retry must be a bool")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> RetryRecord:
        """Build a record from a mapping with exactly the keys of this class."""
        if not isinstance(data, Mapping):
            raise ValueError("record must be a mapping")
        keys = set(data.keys())
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys, key=str)
            unknown = sorted(keys - _RECORD_KEYS, key=str)
            raise ValueError(f"malformed record: missing={missing} unknown={unknown}")
        return cls(service=data["service"], timestamp=data["timestamp"], is_retry=data["is_retry"])


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is in ``[0, 1]``; ``window_seconds`` and
    ``cooldown_seconds`` must be positive; ``min_requests`` must be >= 1.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1
    cooldown_seconds: float = 60.0

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = _check_real("max_retry_ratio", self.max_retry_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("max_retry_ratio must be between 0 and 1")
        if _check_real("window_seconds", self.window_seconds) <= 0:
            raise ValueError("window_seconds must be positive")
        if (
            isinstance(self.min_requests, bool)
            or not isinstance(self.min_requests, int)
            or self.min_requests < 1
        ):
            raise ValueError("min_requests must be an integer of at least 1")
        if _check_real("cooldown_seconds", self.cooldown_seconds) <= 0:
            raise ValueError("cooldown_seconds must be positive")


@dataclass(frozen=True)
class BudgetStatus:
    """Snapshot of one service's window at a given time."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    circuit_open: bool
    opened_at: float | None


class RetryBudgetTracker:
    """Track sliding-window retry ratios and circuit state per service."""

    def __init__(self, budgets: Iterable[ServiceBudget] = ()) -> None:
        self._budgets: dict[str, ServiceBudget] = {}
        self._events: dict[str, deque[tuple[float, bool]]] = {}
        self._opened_at: dict[str, float] = {}
        self._last_seen: dict[str, float] = {}
        for budget in budgets:
            if not isinstance(budget, ServiceBudget):
                raise ValueError("budgets must contain ServiceBudget instances")
            if budget.service in self._budgets:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._budgets[budget.service] = budget
            self._events[budget.service] = deque()

    def _known(self, service: object) -> str:
        _check_service(service)
        if service not in self._budgets:
            raise ValueError(f"unknown service {service!r}")
        return service  # type: ignore[return-value]

    def _refresh(self, service: str, now: float) -> None:
        """Close an expired circuit and drop events outside the window at ``now``."""
        budget = self._budgets[service]
        events = self._events[service]
        opened = self._opened_at.get(service)
        if opened is not None and now - opened >= budget.cooldown_seconds:
            del self._opened_at[service]
            events.clear()
        cutoff = now - budget.window_seconds
        while events and events[0][0] <= cutoff:
            events.popleft()

    def record(self, record: RetryRecord) -> None:
        """Add one request to its service window and open the circuit if over budget."""
        if not isinstance(record, RetryRecord):
            raise ValueError("record must be a RetryRecord")
        service = self._known(record.service)
        timestamp = _check_timestamp("timestamp", record.timestamp)
        last = self._last_seen.get(service)
        if last is not None and timestamp < last:
            raise ValueError("records must arrive in non-decreasing timestamp order")
        self._last_seen[service] = timestamp
        self._refresh(service, timestamp)
        events = self._events[service]
        events.append((timestamp, record.is_retry))
        budget = self._budgets[service]
        requests = len(events)
        retries = sum(1 for _, is_retry in events if is_retry)
        if (
            service not in self._opened_at
            and requests >= budget.min_requests
            and retries / requests > budget.max_retry_ratio
        ):
            self._opened_at[service] = timestamp

    def status(self, service: str, now: float) -> BudgetStatus:
        """Return the window snapshot of ``service`` at ``now``."""
        service = self._known(service)
        current = _check_timestamp("now", now)
        last = self._last_seen.get(service)
        if last is not None and current < last:
            raise ValueError("now must not precede the latest recorded timestamp")
        self._last_seen[service] = current
        self._refresh(service, current)
        events = self._events[service]
        requests = len(events)
        retries = sum(1 for _, is_retry in events if is_retry)
        ratio = retries / requests if requests else 0.0
        opened = self._opened_at.get(service)
        return BudgetStatus(
            service=service,
            requests=requests,
            retries=retries,
            retry_ratio=ratio,
            circuit_open=opened is not None,
            opened_at=opened,
        )

    def statuses(self, now: float) -> tuple[BudgetStatus, ...]:
        """Return the status of every service, ordered by service name."""
        return tuple(self.status(service, now) for service in sorted(self._budgets))
