"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library.  A :class:`RetryBudgetTracker` is configured with one
:class:`ErrorBudget` per service.  Callers feed it :class:`AttemptRecord`
values (one per request attempt, flagged as retry or first attempt) and call
:meth:`RetryBudgetTracker.evaluate` with an explicit ``now`` timestamp.  No
clock is read, so the same inputs always produce the same states.

For each service the window holds the attempts with ``now - window_seconds <
timestamp <= now``.  The retry ratio is ``retries / attempts`` over that window
(``0.0`` when empty).  Circuit transitions happen only inside ``evaluate``:

- ``closed`` -> ``open`` when the window has at least ``min_requests``
  attempts and the retry ratio is greater than ``max_retry_ratio``;
- ``open`` -> ``half_open`` once ``cooldown_seconds`` have elapsed since the
  circuit opened;
- ``half_open`` -> ``closed`` when, counting only attempts recorded after the
  probe began, there are at least ``min_requests`` attempts and the ratio is
  within budget; ``half_open`` -> ``open`` when that ratio exceeds the budget.
  Until enough probe attempts arrive, the circuit stays ``half_open``.

Invalid inputs raise :class:`TypeError` for wrong types and :class:`ValueError`
for wrong values.  Statuses are returned sorted by service name.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "CIRCUIT_STATES",
    "AttemptRecord",
    "CircuitState",
    "ErrorBudget",
    "RetryBudgetTracker",
    "ServiceStatus",
]

CircuitState = Literal["closed", "open", "half_open"]

#: Circuit states, in the order they are documented.
CIRCUIT_STATES: tuple[str, ...] = ("closed", "open", "half_open")


def _check_service(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"service must be a str, not {type(value).__name__}")
    if not value:
        raise ValueError("service must be a non-empty string")
    return value


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float; reject bool, non-numbers, inf and nan."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is the largest tolerated share of retries in a window
    of ``window_seconds``.  The circuit only trips once the window holds at
    least ``min_requests`` attempts.  After opening, the circuit waits
    ``cooldown_seconds`` before a half-open probe.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int
    cooldown_seconds: float

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = _check_real("max_retry_ratio", self.max_retry_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("max_retry_ratio must be within [0, 1]")
        window = _check_real("window_seconds", self.window_seconds)
        if window <= 0.0:
            raise ValueError("window_seconds must be > 0")
        _check_int("min_requests", self.min_requests, 1)
        cooldown = _check_real("cooldown_seconds", self.cooldown_seconds)
        if cooldown < 0.0:
            raise ValueError("cooldown_seconds must be >= 0")


@dataclass(frozen=True)
class AttemptRecord:
    """One request attempt: ``retry`` is True for a retry of a failed call."""

    service: str
    timestamp: float
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_real("timestamp", self.timestamp)
        if not isinstance(self.retry, bool):
            raise TypeError(f"retry must be a bool, not {type(self.retry).__name__}")


@dataclass(frozen=True)
class ServiceStatus:
    """Snapshot of one service's window and circuit after an evaluation."""

    service: str
    state: CircuitState
    window_attempts: int
    window_retries: int
    retry_ratio: float
    opened_at: float | None
    half_open_since: float | None


@dataclass
class _ServiceState:
    budget: ErrorBudget
    attempts: list[tuple[float, bool]] = field(default_factory=list)
    state: str = "closed"
    opened_at: float | None = None
    half_open_since: float | None = None


class RetryBudgetTracker:
    """Track retry ratios per service and move circuits deterministically."""

    def __init__(self, budgets: Iterable[ErrorBudget]) -> None:
        if isinstance(budgets, (str, bytes)) or not isinstance(budgets, Iterable):
            raise TypeError("budgets must be an iterable of ErrorBudget")
        self._services: dict[str, _ServiceState] = {}
        for budget in budgets:
            if not isinstance(budget, ErrorBudget):
                raise TypeError(
                    f"budgets must contain ErrorBudget, not {type(budget).__name__}"
                )
            if budget.service in self._services:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._services[budget.service] = _ServiceState(budget=budget)
        self._last_now: float | None = None

    def record(self, record: AttemptRecord) -> None:
        """Add one attempt to its service's window."""
        if not isinstance(record, AttemptRecord):
            raise TypeError(
                f"record must be an AttemptRecord, not {type(record).__name__}"
            )
        service = self._lookup(record.service)
        service.attempts.append((float(record.timestamp), record.retry))

    def evaluate(self, now: float) -> tuple[ServiceStatus, ...]:
        """Apply circuit transitions at ``now`` and return statuses sorted by service.

        ``now`` must be finite and must not be earlier than the previous call.
        """
        now_value = _check_real("now", now)
        if self._last_now is not None and now_value < self._last_now:
            raise ValueError("now must not be earlier than the previous evaluation")
        self._last_now = now_value
        return tuple(
            self._evaluate_service(name, now_value) for name in sorted(self._services)
        )

    def _lookup(self, service: object) -> _ServiceState:
        name = _check_service(service)
        if name not in self._services:
            raise ValueError(f"no error budget configured for service {name!r}")
        return self._services[name]

    def _evaluate_service(self, name: str, now: float) -> ServiceStatus:
        svc = self._services[name]
        budget = svc.budget
        window_start = now - budget.window_seconds
        # ``now`` never moves backwards, so attempts outside the window (or
        # recorded after ``now``) can be pruned only when already expired.
        svc.attempts = [(ts, retry) for ts, retry in svc.attempts if ts > window_start]

        counted = self._counted(svc, now)
        attempts, retries = len(counted), sum(1 for _, r in counted if r)
        over_budget = attempts >= budget.min_requests and (
            retries / attempts > budget.max_retry_ratio
        )

        if svc.state == "closed":
            if over_budget:
                self._open(svc, now)
        elif svc.state == "open":
            if now - svc.opened_at >= budget.cooldown_seconds:
                svc.state = "half_open"
                svc.half_open_since = now
                svc.opened_at = None
        elif attempts >= budget.min_requests:  # half_open with enough probe data
            if over_budget:
                self._open(svc, now)
            else:
                svc.state = "closed"
                svc.half_open_since = None

        # Report the window that matches the final state.
        counted = self._counted(svc, now)
        attempts, retries = len(counted), sum(1 for _, r in counted if r)
        return ServiceStatus(
            service=name,
            state=svc.state,  # type: ignore[arg-type]
            window_attempts=attempts,
            window_retries=retries,
            retry_ratio=retries / attempts if attempts else 0.0,
            opened_at=svc.opened_at,
            half_open_since=svc.half_open_since,
        )

    @staticmethod
    def _counted(svc: _ServiceState, now: float) -> list[tuple[float, bool]]:
        """Attempts that count toward the current circuit decision at ``now``."""
        if svc.state == "half_open":
            since = svc.half_open_since
            return [(ts, r) for ts, r in svc.attempts if since < ts <= now]
        window_start = now - svc.budget.window_seconds
        return [(ts, r) for ts, r in svc.attempts if window_start < ts <= now]

    @staticmethod
    def _open(svc: _ServiceState, now: float) -> None:
        svc.state = "open"
        svc.opened_at = now
        svc.half_open_since = None
