"""Track sliding-window retry ratios against per-service retry budgets.

Pure standard library.  Each service has a :class:`RetryBudget` declaring the
largest tolerated share of retried requests (``max_retry_ratio``) over a
sliding window of ``window_seconds``.  Requests are recorded with
:meth:`RetryBudgetTracker.record` as ``(timestamp, retried)`` pairs.

The circuit is evaluated from the window alone, so the result is a pure
function of the recorded events and the ``now`` passed in:

- ``open``: at least ``min_requests`` requests fall inside the window and the
  retry ratio is strictly greater than ``max_retry_ratio``;
- ``closed``: otherwise (including when the window holds too few requests).

Events are kept sorted by timestamp, so records may arrive out of order and
the output does not depend on arrival order.  Only events with
``now - window_seconds < timestamp <= now`` count towards the window.
"""

from __future__ import annotations

import math
from bisect import insort
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CIRCUIT_CLOSED",
    "CIRCUIT_OPEN",
    "BudgetStatus",
    "RetryBudget",
    "RetryBudgetTracker",
]

CIRCUIT_CLOSED = "closed"
CIRCUIT_OPEN = "open"


def _require_service(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("service must be a non-empty string")
    return value


def _require_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


@dataclass(frozen=True)
class RetryBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` lies in ``(0, 1]``, ``window_seconds`` is positive and
    ``min_requests`` is at least 1.  Invalid values raise on construction.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _require_service(self.service)
        ratio = _require_real("max_retry_ratio", self.max_retry_ratio)
        if not 0.0 < ratio <= 1.0:
            raise ValueError("max_retry_ratio must be in (0, 1]")
        window = _require_real("window_seconds", self.window_seconds)
        if window <= 0.0:
            raise ValueError("window_seconds must be positive")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an int")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)


@dataclass(frozen=True)
class BudgetStatus:
    """Window snapshot and circuit state for one service at a given time."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    circuit: str

    @property
    def is_open(self) -> bool:
        return self.circuit == CIRCUIT_OPEN


@dataclass
class _ServiceState:
    budget: RetryBudget
    # Sorted (timestamp, retried) pairs; sorting keeps results order-independent.
    events: list[tuple[float, bool]] = field(default_factory=list)


class RetryBudgetTracker:
    """Record requests per service and report budget status over a window."""

    def __init__(self, budgets: Iterable[RetryBudget] = ()) -> None:
        self._services: dict[str, _ServiceState] = {}
        for budget in budgets:
            if not isinstance(budget, RetryBudget):
                raise TypeError("budgets must contain RetryBudget instances")
            if budget.service in self._services:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._services[budget.service] = _ServiceState(budget)

    @property
    def services(self) -> tuple[str, ...]:
        """Registered service names, sorted."""
        return tuple(sorted(self._services))

    def _state(self, service: object) -> _ServiceState:
        name = _require_service(service)
        try:
            return self._services[name]
        except KeyError:
            raise ValueError(f"unknown service {name!r}") from None

    def record(self, service: str, timestamp: float, retried: bool) -> None:
        """Record one request for ``service`` at ``timestamp``."""
        state = self._state(service)
        if not isinstance(retried, bool):
            raise TypeError("retried must be a bool")
        insort(state.events, (_require_real("timestamp", timestamp), retried))

    def status(self, service: str, now: float) -> BudgetStatus:
        """Return the window snapshot and circuit state for ``service``."""
        state = self._state(service)
        current = _require_real("now", now)
        budget = state.budget
        lower = current - budget.window_seconds
        in_window = [retried for ts, retried in state.events if lower < ts <= current]
        requests = len(in_window)
        retries = sum(1 for retried in in_window if retried)
        ratio = retries / requests if requests else 0.0
        is_open = requests >= budget.min_requests and ratio > budget.max_retry_ratio
        return BudgetStatus(
            service=budget.service,
            requests=requests,
            retries=retries,
            retry_ratio=ratio,
            circuit=CIRCUIT_OPEN if is_open else CIRCUIT_CLOSED,
        )

    def statuses(self, now: float) -> list[BudgetStatus]:
        """Return statuses for every registered service, sorted by service name."""
        return [self.status(name, now) for name in self.services]
