"""Track sliding-window retry ratios against per-service error budgets.

Variant d28f-077.  Every request observed for a service is a
:class:`RequestRecord` carrying a timestamp (seconds) and whether it was a
retry.  For each service a :class:`RetryBudget` defines:

* ``window_s``: the sliding window length; a record at time ``t`` sees every
  record of the same service with a timestamp in ``(t - window_s, t]``;
* ``max_retry_ratio``: the budget, ``retries / requests`` in the window;
* ``min_requests``: the window must hold at least this many requests before
  the budget is enforced;
* ``cooldown_s``: how long an open circuit stays open at minimum.

Circuit transitions are evaluated after every record, in record order:

* ``closed -> open`` when the window holds at least ``min_requests`` requests
  and its retry ratio is strictly greater than ``max_retry_ratio``;
* ``open -> closed`` when at least ``cooldown_s`` has elapsed since the circuit
  opened and the window is no longer over budget.

:func:`evaluate_retry_budgets` orders records by ``(timestamp, service)``
(ties keep input order) so results do not depend on input ordering across
services.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "CircuitState",
    "RequestRecord",
    "RetryBudget",
    "RetryBudgetReport",
    "RetryBudgetTracker",
    "ServiceStatus",
    "Transition",
    "evaluate_retry_budgets",
    "parse_record",
]

CircuitState = Literal["closed", "open"]

_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _check_service(service: object) -> str:
    if not isinstance(service, str) or not service.strip():
        raise ValueError("service must be a non-empty string")
    return service


def _check_number(name: str, value: object, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (positive and value == 0):
        bound = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be {bound}")
    return float(value)


@dataclass(frozen=True)
class RetryBudget:
    """Error budget policy for one service."""

    window_s: float
    max_retry_ratio: float
    min_requests: int = 1
    cooldown_s: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "window_s", _check_number("window_s", self.window_s, positive=True)
        )
        ratio = _check_number("max_retry_ratio", self.max_retry_ratio)
        if ratio > 1:
            raise ValueError("max_retry_ratio must be at most 1")
        object.__setattr__(self, "max_retry_ratio", ratio)
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an integer")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")
        object.__setattr__(
            self, "cooldown_s", _check_number("cooldown_s", self.cooldown_s)
        )


@dataclass(frozen=True)
class RequestRecord:
    """One request observed for a service."""

    service: str
    timestamp: float
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        object.__setattr__(
            self, "timestamp", _check_number("timestamp", self.timestamp)
        )
        if not isinstance(self.retry, bool):
            raise TypeError("retry must be a bool")


@dataclass(frozen=True)
class Transition:
    """A circuit state change for a service."""

    service: str
    timestamp: float
    from_state: CircuitState
    to_state: CircuitState
    requests: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class ServiceStatus:
    """Window totals and circuit state of a service after its latest record."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    state: CircuitState
    opened_at: float | None


@dataclass(frozen=True)
class RetryBudgetReport:
    """Result of :func:`evaluate_retry_budgets`."""

    statuses: tuple[ServiceStatus, ...]
    transitions: tuple[Transition, ...]

    @property
    def open_services(self) -> tuple[str, ...]:
        return tuple(s.service for s in self.statuses if s.state == "open")


def parse_record(raw: Mapping[str, Any]) -> RequestRecord:
    """Build a :class:`RequestRecord` from a mapping with exactly the keys
    ``service``, ``timestamp`` and ``retry``."""
    if not isinstance(raw, Mapping):
        raise TypeError("record must be a mapping")
    keys = set(raw)
    missing = sorted(_RECORD_KEYS - keys)
    if missing:
        raise ValueError(f"record is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in keys - _RECORD_KEYS)
    if unknown:
        raise ValueError(f"record has unknown keys: {', '.join(unknown)}")
    return RequestRecord(
        service=raw["service"], timestamp=raw["timestamp"], retry=raw["retry"]
    )


class _ServiceWindow:
    def __init__(self, service: str, budget: RetryBudget) -> None:
        self.service = service
        self.budget = budget
        self.events: deque[tuple[float, bool]] = deque()
        self.retries = 0
        self.state: CircuitState = "closed"
        self.opened_at: float | None = None

    def ratio(self) -> float:
        return self.retries / len(self.events) if self.events else 0.0

    def over_budget(self) -> bool:
        return (
            len(self.events) >= self.budget.min_requests
            and self.ratio() > self.budget.max_retry_ratio
        )

    def add(self, timestamp: float, retry: bool) -> Transition | None:
        self.events.append((timestamp, retry))
        self.retries += retry
        horizon = timestamp - self.budget.window_s
        while self.events[0][0] <= horizon:
            _, expired_retry = self.events.popleft()
            self.retries -= expired_retry

        previous = self.state
        if self.state == "closed" and self.over_budget():
            self.state, self.opened_at = "open", timestamp
        elif (
            self.state == "open"
            and self.opened_at is not None
            and timestamp - self.opened_at >= self.budget.cooldown_s
            and not self.over_budget()
        ):
            self.state, self.opened_at = "closed", None
        if self.state == previous:
            return None
        return Transition(
            service=self.service,
            timestamp=timestamp,
            from_state=previous,
            to_state=self.state,
            requests=len(self.events),
            retries=self.retries,
            retry_ratio=self.ratio(),
        )

    def status(self) -> ServiceStatus:
        return ServiceStatus(
            service=self.service,
            requests=len(self.events),
            retries=self.retries,
            retry_ratio=self.ratio(),
            max_retry_ratio=self.budget.max_retry_ratio,
            state=self.state,
            opened_at=self.opened_at,
        )


class RetryBudgetTracker:
    """Incremental tracker; records must arrive in non-decreasing time order."""

    def __init__(
        self,
        budgets: Mapping[str, RetryBudget],
        default: RetryBudget | None = None,
    ) -> None:
        if not isinstance(budgets, Mapping):
            raise TypeError("budgets must be a mapping of service to RetryBudget")
        for service, budget in budgets.items():
            _check_service(service)
            if not isinstance(budget, RetryBudget):
                raise TypeError(f"budget for {service!r} must be a RetryBudget")
        if default is not None and not isinstance(default, RetryBudget):
            raise TypeError("default must be a RetryBudget or None")
        self._budgets = dict(budgets)
        self._default = default
        self._windows: dict[str, _ServiceWindow] = {}
        self._last_timestamp: float | None = None

    def record(self, record: RequestRecord) -> Transition | None:
        """Add a record; return the circuit transition it caused, if any."""
        if not isinstance(record, RequestRecord):
            raise TypeError("record must be a RequestRecord")
        if self._last_timestamp is not None and record.timestamp < self._last_timestamp:
            raise ValueError(
                f"timestamp {record.timestamp} is earlier than {self._last_timestamp}"
            )
        window = self._windows.get(record.service)
        if window is None:
            budget = self._budgets.get(record.service, self._default)
            if budget is None:
                raise KeyError(f"no retry budget for service {record.service!r}")
            window = self._windows[record.service] = _ServiceWindow(
                record.service, budget
            )
        self._last_timestamp = record.timestamp
        return window.add(record.timestamp, record.retry)

    def status(self, service: str) -> ServiceStatus:
        """Return the status of a service that has seen at least one record."""
        _check_service(service)
        if service not in self._windows:
            raise KeyError(f"no records for service {service!r}")
        return self._windows[service].status()

    def statuses(self) -> tuple[ServiceStatus, ...]:
        """Return the status of every seen service, sorted by service name."""
        return tuple(self._windows[name].status() for name in sorted(self._windows))


def evaluate_retry_budgets(
    records: Iterable[RequestRecord | Mapping[str, Any]],
    budgets: Mapping[str, RetryBudget],
    default: RetryBudget | None = None,
) -> RetryBudgetReport:
    """Replay ``records`` (records or raw mappings) in deterministic order.

    Malformed records raise ``ValueError``/``TypeError`` naming their index.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of records")
    tracker = RetryBudgetTracker(budgets, default)
    parsed: list[RequestRecord] = []
    for index, raw in enumerate(records):
        try:
            parsed.append(raw if isinstance(raw, RequestRecord) else parse_record(raw))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
    parsed.sort(key=lambda r: (r.timestamp, r.service))
    transitions = [t for r in parsed if (t := tracker.record(r)) is not None]
    return RetryBudgetReport(statuses=tracker.statuses(), transitions=tuple(transitions))
