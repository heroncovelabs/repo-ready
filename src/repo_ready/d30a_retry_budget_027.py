"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library.  A :class:`RetryBudgetTracker` is configured with one
:class:`ServiceBudget` per service.  Each request attempt is recorded as a
:class:`RetryObservation` (service, timestamp, whether it was a retry).

For an evaluation time ``now`` the tracker looks at the observations whose
timestamp lies in the half-open window ``(now - window_seconds, now]``.
The retry ratio is ``retries / requests`` over that window.  A service's
circuit is:

- ``open`` when there are at least ``min_requests`` requests in the window
  and the retry ratio is greater than ``max_retry_ratio`` (the error budget);
- ``closed`` otherwise.

Circuit state is a pure function of the observations in the window, so the
same inputs always give the same statuses.  :meth:`RetryBudgetTracker.evaluate`
also records a :class:`CircuitTransition` whenever a service's state differs
from the state seen at the previous evaluation.  Services are reported in
name order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Final, Literal

__all__ = [
    "CIRCUIT_CLOSED",
    "CIRCUIT_OPEN",
    "CircuitState",
    "CircuitTransition",
    "RetryBudgetStatus",
    "RetryBudgetTracker",
    "RetryObservation",
    "ServiceBudget",
    "evaluate_retry_budget",
]

CIRCUIT_CLOSED: Final = "closed"
CIRCUIT_OPEN: Final = "open"

CircuitState = Literal["closed", "open"]

_CLOSED: CircuitState = "closed"
_OPEN: CircuitState = "open"


def _require_service(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, not {type(value).__name__}")
    return value


def _require_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _require_positive_window(value: object, name: str) -> float:
    number = _require_finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be greater than 0")
    return number


def _require_min_requests(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"min_requests must be an int, not {type(value).__name__}"
        )
    if value < 1:
        raise ValueError("min_requests must be at least 1")
    return value


@dataclass(frozen=True)
class RetryObservation:
    """One request attempt against a service."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _require_service(self.service, "service")
        object.__setattr__(
            self, "timestamp", _require_finite(self.timestamp, "timestamp")
        )
        _require_bool(self.is_retry, "is_retry")


@dataclass(frozen=True)
class ServiceBudget:
    """Retry error budget for one service.

    ``max_retry_ratio`` is the largest tolerated share of retries in a
    window, with ``0 < max_retry_ratio <= 1``.  ``window_seconds`` is the
    sliding window length and must be positive.  ``min_requests`` is the
    number of requests a window needs before the circuit may open.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _require_service(self.service, "service")
        ratio = _require_finite(self.max_retry_ratio, "max_retry_ratio")
        if not 0 < ratio <= 1:
            raise ValueError("max_retry_ratio must be in the range (0, 1]")
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(
            self,
            "window_seconds",
            _require_positive_window(self.window_seconds, "window_seconds"),
        )
        object.__setattr__(self, "min_requests", _require_min_requests(self.min_requests))


@dataclass(frozen=True)
class RetryBudgetStatus:
    """Retry statistics and circuit state of one service at one time."""

    service: str
    evaluated_at: float
    requests: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    circuit: CircuitState

    @property
    def is_open(self) -> bool:
        return self.circuit == _OPEN


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state seen by the tracker."""

    service: str
    at: float
    previous: CircuitState
    current: CircuitState


def _coerce_observation(item: object) -> RetryObservation:
    if isinstance(item, RetryObservation):
        return item
    raise TypeError(
        f"observation must be a RetryObservation, not {type(item).__name__}"
    )


def _coerce_budget(item: object) -> ServiceBudget:
    if isinstance(item, ServiceBudget):
        return item
    raise TypeError(f"budget must be a ServiceBudget, not {type(item).__name__}")


def _status(
    budget: ServiceBudget,
    observations: Iterable[RetryObservation],
    now: float,
) -> RetryBudgetStatus:
    cutoff = now - budget.window_seconds
    requests = 0
    retries = 0
    for obs in observations:
        if obs.service != budget.service:
            continue
        if not cutoff < obs.timestamp <= now:
            continue
        requests += 1
        if obs.is_retry:
            retries += 1
    ratio = retries / requests if requests else 0.0
    tripped = requests >= budget.min_requests and ratio > budget.max_retry_ratio
    return RetryBudgetStatus(
        service=budget.service,
        evaluated_at=now,
        requests=requests,
        retries=retries,
        retry_ratio=ratio,
        max_retry_ratio=budget.max_retry_ratio,
        circuit=_OPEN if tripped else _CLOSED,
    )


def evaluate_retry_budget(
    observations: Iterable[RetryObservation],
    budgets: Iterable[ServiceBudget],
    now: float,
) -> tuple[RetryBudgetStatus, ...]:
    """Return one status per budget, ordered by service name.

    Observations for services without a budget are accepted and ignored.
    Raises ``ValueError`` if two budgets name the same service.
    """
    now_value = _require_finite(now, "now")
    obs_list = [_coerce_observation(o) for o in observations]
    budget_list = [_coerce_budget(b) for b in budgets]
    seen: set[str] = set()
    for budget in budget_list:
        if budget.service in seen:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        seen.add(budget.service)
    return tuple(
        _status(b, obs_list, now_value)
        for b in sorted(budget_list, key=lambda b: b.service)
    )


@dataclass
class RetryBudgetTracker:
    """Track observations against budgets and record circuit transitions.

    The tracker is configured with unique budgets.  :meth:`record` rejects
    observations for services without a budget.  :meth:`evaluate` returns
    the statuses at ``now`` and appends a :class:`CircuitTransition` for each
    service whose circuit state changed since the previous evaluation.
    All services start closed.
    """

    budgets: Iterable[ServiceBudget]
    _budgets: dict[str, ServiceBudget] = field(init=False, repr=False)
    _observations: list[RetryObservation] = field(
        init=False, repr=False, default_factory=list
    )
    _states: dict[str, CircuitState] = field(init=False, repr=False)
    _transitions: list[CircuitTransition] = field(
        init=False, repr=False, default_factory=list
    )

    def __post_init__(self) -> None:
        budgets: dict[str, ServiceBudget] = {}
        for item in self.budgets:
            budget = _coerce_budget(item)
            if budget.service in budgets:
                raise ValueError(
                    f"duplicate budget for service {budget.service!r}"
                )
            budgets[budget.service] = budget
        self._budgets = budgets
        self._states = {name: _CLOSED for name in budgets}

    def record(self, observation: RetryObservation) -> None:
        obs = _coerce_observation(observation)
        if obs.service not in self._budgets:
            raise ValueError(f"no budget configured for service {obs.service!r}")
        self._observations.append(obs)

    def evaluate(self, now: float) -> tuple[RetryBudgetStatus, ...]:
        now_value = _require_finite(now, "now")
        statuses = []
        for name in sorted(self._budgets):
            status = _status(self._budgets[name], self._observations, now_value)
            previous = self._states[name]
            if status.circuit != previous:
                self._transitions.append(
                    CircuitTransition(
                        service=name,
                        at=now_value,
                        previous=previous,
                        current=status.circuit,
                    )
                )
                self._states[name] = status.circuit
            statuses.append(status)
        return tuple(statuses)

    @property
    def transitions(self) -> tuple[CircuitTransition, ...]:
        return tuple(self._transitions)

    def state(self, service: str) -> CircuitState:
        name = _require_service(service, "service")
        if name not in self._states:
            raise ValueError(f"no budget configured for service {name!r}")
        return self._states[name]
