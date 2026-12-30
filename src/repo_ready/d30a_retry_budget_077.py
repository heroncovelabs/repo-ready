"""Sliding-window retry budgets with deterministic circuit transitions (d30a-077).

Each service has an :class:`ErrorBudget` that caps the retry ratio (retries
divided by requests) inside a sliding time window.  Retry observations are
replayed in timestamp order through a three-state circuit:

* ``closed`` - normal operation.  When the window holds at least
  ``min_requests`` requests and its retry ratio exceeds ``max_retry_ratio``
  the circuit opens.
* ``open`` - retries are over budget.  After ``cooldown_s`` seconds the
  circuit moves to ``half_open``.
* ``half_open`` - a probe state.  The window is cleared when the probe starts,
  so only observations made after the cooldown count.  A breach reopens the
  circuit; ``min_requests`` requests without a breach close it again.

The replay is a pure function of its inputs: observations are ordered by
``(timestamp_s, requests, retries)`` per service, so the result does not depend
on input order.  Services are reported sorted by name.

Invalid arguments raise :class:`TypeError` when the type is wrong and
:class:`ValueError` when the value is out of range.  Error messages name the
field but never echo the offending value.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Optional

__all__ = [
    "CircuitState",
    "CircuitTransition",
    "ErrorBudget",
    "RetryBudgetReport",
    "RetryObservation",
    "ServiceRetryStatus",
    "evaluate_retry_budgets",
]


class CircuitState(str, Enum):
    """State of a per-service retry circuit."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class RetryObservation:
    """Requests and retries seen by ``service`` at ``timestamp_s``.

    ``retries`` may not exceed ``requests``: each request is retried at most
    once in this model, so the retry ratio lies in ``[0, 1]``.
    """

    service: str
    timestamp_s: float
    requests: int
    retries: int

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        _check_finite(self.timestamp_s, "timestamp_s")
        _check_count(self.requests, "requests")
        _check_count(self.retries, "retries")
        if self.retries > self.requests:
            raise ValueError("retries must not exceed requests")


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is in ``(0, 1]``.  ``window_s`` is the sliding window
    length in seconds (> 0).  ``min_requests`` (>= 1) is the number of requests
    needed in the window before a breach can open the circuit.  ``cooldown_s``
    (>= 0) is how long an open circuit waits before probing.
    """

    service: str
    max_retry_ratio: float
    window_s: float
    min_requests: int
    cooldown_s: float

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        _check_finite(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 < float(self.max_retry_ratio) <= 1.0:
            raise ValueError("max_retry_ratio must be in (0, 1]")
        _check_finite(self.window_s, "window_s")
        if float(self.window_s) <= 0.0:
            raise ValueError("window_s must be > 0")
        _check_count(self.min_requests, "min_requests")
        if self.min_requests < 1:
            raise ValueError("min_requests must be >= 1")
        _check_finite(self.cooldown_s, "cooldown_s")
        if float(self.cooldown_s) < 0.0:
            raise ValueError("cooldown_s must be >= 0")


@dataclass(frozen=True)
class CircuitTransition:
    """One state change, with the window totals at the moment it happened."""

    service: str
    at_s: float
    from_state: CircuitState
    to_state: CircuitState
    window_requests: int
    window_retries: int
    window_ratio: Optional[float]


@dataclass(frozen=True)
class ServiceRetryStatus:
    """Retry budget status for one service at ``now_s``.

    ``window_ratio`` is ``None`` when the window holds no requests.
    ``budget_remaining`` is ``max_retry_ratio * window_requests - window_retries``
    and goes negative once the budget is spent.
    """

    service: str
    state: CircuitState
    window_requests: int
    window_retries: int
    window_ratio: Optional[float]
    budget_remaining: float


@dataclass(frozen=True)
class RetryBudgetReport:
    """Result of :func:`evaluate_retry_budgets`.

    ``services`` is sorted by name.  ``transitions`` is ordered by service
    name, then by the order in which the transitions happened.
    """

    services: tuple[ServiceRetryStatus, ...]
    transitions: tuple[CircuitTransition, ...]


def evaluate_retry_budgets(
    observations: Sequence[RetryObservation],
    budgets: Sequence[ErrorBudget],
    *,
    now_s: float,
) -> RetryBudgetReport:
    """Replay ``observations`` against ``budgets`` and report status at ``now_s``.

    Every observation must reference a service with exactly one budget, and no
    observation may be later than ``now_s``.  Services with a budget but no
    observations are reported as ``closed`` with an empty window.
    """
    if not isinstance(observations, Sequence) or isinstance(observations, (str, bytes)):
        raise TypeError("observations must be a sequence of RetryObservation")
    if not isinstance(budgets, Sequence) or isinstance(budgets, (str, bytes)):
        raise TypeError("budgets must be a sequence of ErrorBudget")
    _check_finite(now_s, "now_s")
    now = float(now_s)

    budget_by_service: dict[str, ErrorBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ErrorBudget):
            raise TypeError("budgets must contain only ErrorBudget records")
        if budget.service in budget_by_service:
            raise ValueError("duplicate ErrorBudget for a service")
        budget_by_service[budget.service] = budget

    grouped: dict[str, list[RetryObservation]] = {name: [] for name in budget_by_service}
    for observation in observations:
        if not isinstance(observation, RetryObservation):
            raise TypeError("observations must contain only RetryObservation records")
        if observation.service not in grouped:
            raise ValueError("observation references a service without an ErrorBudget")
        if float(observation.timestamp_s) > now:
            raise ValueError("observation timestamp is later than now_s")
        grouped[observation.service].append(observation)

    statuses: list[ServiceRetryStatus] = []
    transitions: list[CircuitTransition] = []
    for name in sorted(budget_by_service):
        status, service_transitions = _replay_service(
            budget_by_service[name], grouped[name], now
        )
        statuses.append(status)
        transitions.extend(service_transitions)

    return RetryBudgetReport(services=tuple(statuses), transitions=tuple(transitions))


def _replay_service(
    budget: ErrorBudget, observations: list[RetryObservation], now: float
) -> tuple[ServiceRetryStatus, list[CircuitTransition]]:
    ordered = sorted(
        observations, key=lambda o: (float(o.timestamp_s), o.requests, o.retries)
    )
    window_s = float(budget.window_s)
    cooldown_s = float(budget.cooldown_s)
    max_ratio = float(budget.max_retry_ratio)

    state = CircuitState.CLOSED
    opened_at = 0.0
    window: list[RetryObservation] = []
    transitions: list[CircuitTransition] = []

    def move(new_state: CircuitState, at: float) -> None:
        nonlocal state
        requests, retries = _totals(window)
        transitions.append(
            CircuitTransition(
                service=budget.service,
                at_s=at,
                from_state=state,
                to_state=new_state,
                window_requests=requests,
                window_retries=retries,
                window_ratio=_ratio(requests, retries),
            )
        )
        state = new_state

    def prune(at: float) -> None:
        nonlocal window
        window = [o for o in window if float(o.timestamp_s) > at - window_s]

    def advance(at: float) -> None:
        nonlocal window
        if state is CircuitState.OPEN and opened_at + cooldown_s <= at:
            expiry = opened_at + cooldown_s
            prune(expiry)
            move(CircuitState.HALF_OPEN, expiry)
            window = []
        prune(at)

    index = 0
    while index < len(ordered):
        at = float(ordered[index].timestamp_s)
        group: list[RetryObservation] = []
        while index < len(ordered) and float(ordered[index].timestamp_s) == at:
            group.append(ordered[index])
            index += 1

        advance(at)
        window.extend(group)
        requests, retries = _totals(window)
        breach = requests >= budget.min_requests and retries > max_ratio * requests

        if state is CircuitState.CLOSED and breach:
            move(CircuitState.OPEN, at)
            opened_at = at
        elif state is CircuitState.HALF_OPEN:
            if breach:
                move(CircuitState.OPEN, at)
                opened_at = at
            elif requests >= budget.min_requests:
                move(CircuitState.CLOSED, at)

    advance(now)
    requests, retries = _totals(window)
    status = ServiceRetryStatus(
        service=budget.service,
        state=state,
        window_requests=requests,
        window_retries=retries,
        window_ratio=_ratio(requests, retries),
        budget_remaining=max_ratio * requests - retries,
    )
    return status, transitions


def _totals(window: Sequence[RetryObservation]) -> tuple[int, int]:
    return (
        sum(o.requests for o in window),
        sum(o.retries for o in window),
    )


def _ratio(requests: int, retries: int) -> Optional[float]:
    if requests == 0:
        return None
    return retries / requests


def _check_service(value: object, field: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


def _check_finite(value: object, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")


def _check_count(value: object, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int")
    if value < 0:
        raise ValueError(f"{field} must be >= 0")
