"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library (variant d30b-107).

Each :class:`RetryEvent` records one request attempt for a service at an
integer timestamp (seconds), flagged with whether that attempt was a retry.
Each :class:`ServiceBudget` declares the error budget for a service: the
largest fraction of requests in a sliding window that may be retries
(``max_retry_ratio``), the window length, the minimum number of requests
needed before the budget is enforced, and the cooldown during which the
circuit stays open after a breach.

:func:`evaluate_retry_budgets` replays the events in timestamp order.  The
circuit is evaluated at every distinct event timestamp and at ``now``:

- a closed circuit opens at ``t`` when the window ``(t - window, t]`` holds at
  least ``min_requests`` requests and its retry ratio is strictly greater than
  ``max_retry_ratio`` (compared exactly with :class:`fractions.Fraction`);
- an open circuit closes at ``opened_at + open_seconds`` (recorded as a
  transition at that instant, before any evaluation at the same instant).

Ratios are never evaluated between those points, so the result depends only on
the inputs.  Every value is validated; malformed input raises ``TypeError`` for
a wrong type and ``ValueError`` for a wrong value.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "CircuitTransition",
    "RetryEvent",
    "ServiceBudget",
    "ServiceRetryStatus",
    "evaluate_retry_budgets",
]

CLOSED = "closed"
OPEN = "open"


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_service(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"service must be a str, got {type(value).__name__}")
    if not value or value != value.strip():
        raise ValueError(f"service must be a non-empty string without surrounding whitespace, got {value!r}")
    return value


@dataclass(frozen=True)
class RetryEvent:
    """One request attempt: ``is_retry`` is True when it was a retry."""

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.is_retry, bool):
            raise TypeError(f"is_retry must be a bool, got {type(self.is_retry).__name__}")


@dataclass(frozen=True)
class ServiceBudget:
    """Retry error budget for one service.

    ``max_retry_ratio`` is a real number in ``[0, 1]``; ``window_seconds`` and
    ``min_requests`` must be >= 1; ``open_seconds`` (cooldown) must be >= 0.
    """

    service: str
    max_retry_ratio: float
    window_seconds: int
    min_requests: int
    open_seconds: int

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError(f"max_retry_ratio must be a real number, got {type(ratio).__name__}")
        if isinstance(ratio, float) and not math.isfinite(ratio):
            raise ValueError(f"max_retry_ratio must be finite, got {ratio!r}")
        if not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        object.__setattr__(self, "max_retry_ratio", float(ratio))
        _check_int("window_seconds", self.window_seconds, 1)
        _check_int("min_requests", self.min_requests, 1)
        _check_int("open_seconds", self.open_seconds, 0)


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change for ``service`` at ``at`` (seconds)."""

    service: str
    at: int
    from_state: str
    to_state: str


@dataclass(frozen=True)
class ServiceRetryStatus:
    """Circuit state and window statistics for one service at ``now``."""

    service: str
    state: str
    requests_in_window: int
    retries_in_window: int
    retry_ratio: float
    open_until: int | None
    transitions: tuple[CircuitTransition, ...] = field(default_factory=tuple)


def _window_counts(events: Sequence[RetryEvent], at: int, window: int) -> tuple[int, int]:
    requests = 0
    retries = 0
    for event in events:
        if at - window < event.timestamp <= at:
            requests += 1
            if event.is_retry:
                retries += 1
    return requests, retries


def _simulate(
    budget: ServiceBudget, events: list[RetryEvent], now: int
) -> ServiceRetryStatus:
    transitions: list[CircuitTransition] = []
    state = CLOSED
    open_until: int | None = None
    points = sorted({event.timestamp for event in events} | {now})
    for at in points:
        if state == OPEN and open_until is not None and open_until <= at:
            transitions.append(CircuitTransition(budget.service, open_until, OPEN, CLOSED))
            state = CLOSED
            open_until = None
        if state == CLOSED:
            requests, retries = _window_counts(events, at, budget.window_seconds)
            if requests >= budget.min_requests and Fraction(retries, requests) > Fraction(budget.max_retry_ratio):
                state = OPEN
                open_until = at + budget.open_seconds
                transitions.append(CircuitTransition(budget.service, at, CLOSED, OPEN))
                if open_until <= at:
                    # Zero cooldown: the circuit closes again straight away.
                    transitions.append(CircuitTransition(budget.service, at, OPEN, CLOSED))
                    state = CLOSED
                    open_until = None
    requests, retries = _window_counts(events, now, budget.window_seconds)
    ratio = retries / requests if requests else 0.0
    return ServiceRetryStatus(
        service=budget.service,
        state=state,
        requests_in_window=requests,
        retries_in_window=retries,
        retry_ratio=ratio,
        open_until=open_until,
        transitions=tuple(transitions),
    )


def evaluate_retry_budgets(
    events: Sequence[RetryEvent],
    budgets: Sequence[ServiceBudget],
    now: int,
) -> tuple[ServiceRetryStatus, ...]:
    """Replay ``events`` against ``budgets`` and report each service at ``now``.

    Results are sorted by service name.  Raises ``TypeError`` for wrongly typed
    arguments and ``ValueError`` for duplicate budgets, events for a service
    with no budget, or events later than ``now``.
    """
    if not isinstance(events, (list, tuple)):
        raise TypeError(f"events must be a list or tuple, got {type(events).__name__}")
    if not isinstance(budgets, (list, tuple)):
        raise TypeError(f"budgets must be a list or tuple, got {type(budgets).__name__}")
    _check_int("now", now, 0)

    by_service: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise TypeError(f"budgets must hold ServiceBudget, got {type(budget).__name__}")
        if budget.service in by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        by_service[budget.service] = budget

    grouped: dict[str, list[RetryEvent]] = {name: [] for name in by_service}
    for event in events:
        if not isinstance(event, RetryEvent):
            raise TypeError(f"events must hold RetryEvent, got {type(event).__name__}")
        if event.service not in by_service:
            raise ValueError(f"event for service {event.service!r} has no budget")
        if event.timestamp > now:
            raise ValueError(f"event timestamp {event.timestamp} is after now={now}")
        grouped[event.service].append(event)

    return tuple(
        _simulate(by_service[name], sorted(grouped[name], key=lambda e: (e.timestamp, e.is_retry)), now)
        for name in sorted(by_service)
    )
