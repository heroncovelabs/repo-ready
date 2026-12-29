"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library.  A :class:`RetryBudget` declares, for one service, the
largest share of requests that may be retries (``max_retry_ratio``) measured
over a sliding window of ``window_seconds``.  A window is exceeded when it
holds at least ``min_requests`` requests and its retry ratio is strictly
greater than the budget.

When a window is exceeded the circuit opens and stays open for
``cooldown_seconds``; once the cooldown has elapsed the circuit closes and the
window is evaluated again.  Transitions are computed by replaying the
:class:`RetryEvent` records in timestamp order, so the same input always
produces the same report regardless of the order the events were supplied in.

:func:`evaluate_retry_budget` reports the state at ``now``.  Events for other
services are ignored; malformed records raise :class:`TypeError` and invalid
values raise :class:`ValueError`.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CIRCUIT_CLOSED",
    "CIRCUIT_OPEN",
    "RetryBudget",
    "RetryBudgetReport",
    "RetryEvent",
    "evaluate_retry_budget",
    "evaluate_retry_budgets",
]

CIRCUIT_CLOSED = "closed"
CIRCUIT_OPEN = "open"


def _check_service(value: object, field: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


def _check_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


@dataclass(frozen=True)
class RetryEvent:
    """One request observed for ``service``; ``retried`` marks a retry attempt."""

    service: str
    timestamp: float
    retried: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        timestamp = _check_number(self.timestamp, "timestamp")
        if timestamp < 0:
            raise ValueError("timestamp must not be negative")
        if not isinstance(self.retried, bool):
            raise TypeError("retried must be a bool")
        object.__setattr__(self, "timestamp", timestamp)


@dataclass(frozen=True)
class RetryBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` lies in ``(0, 1]``; ``window_seconds`` and
    ``cooldown_seconds`` are positive; ``min_requests`` is at least 1.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1
    cooldown_seconds: float = 60.0

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        ratio = _check_number(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 < ratio <= 1.0:
            raise ValueError("max_retry_ratio must be in (0, 1]")
        window = _check_number(self.window_seconds, "window_seconds")
        if window <= 0:
            raise ValueError("window_seconds must be positive")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an int")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")
        cooldown = _check_number(self.cooldown_seconds, "cooldown_seconds")
        if cooldown <= 0:
            raise ValueError("cooldown_seconds must be positive")
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class RetryBudgetReport:
    """State of one budget at ``now``.

    ``opened_at`` is the instant the circuit last opened, or ``None`` when the
    circuit is closed.  ``exceeded`` reports whether the current window is over
    budget, independently of the circuit state.
    """

    service: str
    now: float
    requests: int
    retries: int
    retry_ratio: float
    exceeded: bool
    circuit: str
    opened_at: float | None


def _window_counts(events: list[RetryEvent], window: float, at: float) -> tuple[int, int]:
    requests = 0
    retries = 0
    for event in events:
        if event.timestamp <= at and event.timestamp > at - window:
            requests += 1
            retries += event.retried
    return requests, retries


def _is_exceeded(budget: RetryBudget, requests: int, retries: int) -> bool:
    return requests >= budget.min_requests and retries / requests > budget.max_retry_ratio


def evaluate_retry_budget(
    budget: RetryBudget, events: Iterable[RetryEvent], now: float
) -> RetryBudgetReport:
    """Replay ``events`` for ``budget`` and report its state at ``now``.

    Raises :class:`TypeError` for a non-:class:`RetryBudget` budget, non-iterable
    events, or events that are not :class:`RetryEvent`; :class:`ValueError` for
    an event later than ``now`` or a non-finite / negative ``now``.
    """
    if not isinstance(budget, RetryBudget):
        raise TypeError("budget must be a RetryBudget")
    now_value = _check_number(now, "now")
    if now_value < 0:
        raise ValueError("now must not be negative")
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise TypeError("events must be an iterable of RetryEvent")

    relevant: list[RetryEvent] = []
    for event in events:
        if not isinstance(event, RetryEvent):
            raise TypeError("events must contain only RetryEvent records")
        if event.service != budget.service:
            continue
        if event.timestamp > now_value:
            raise ValueError(f"event at {event.timestamp} is after now={now_value}")
        relevant.append(event)
    relevant.sort(key=lambda event: (event.timestamp, event.retried))

    # Candidate instants: each event, the moment an event slides out of the
    # window, and ``now``.  Cooldown expiries are added as they are opened.
    instants: list[float] = [now_value]
    for event in relevant:
        instants.append(event.timestamp)
        expiry = event.timestamp + budget.window_seconds
        if expiry <= now_value:
            instants.append(expiry)
    heapq.heapify(instants)

    is_open = False
    opened_at: float | None = None
    last: float | None = None
    while instants:
        at = heapq.heappop(instants)
        if at == last:
            continue
        last = at
        if is_open and opened_at is not None and at >= opened_at + budget.cooldown_seconds:
            is_open = False
            opened_at = None
        if not is_open:
            requests, retries = _window_counts(relevant, budget.window_seconds, at)
            if _is_exceeded(budget, requests, retries):
                is_open = True
                opened_at = at
                expiry = at + budget.cooldown_seconds
                if expiry <= now_value:
                    heapq.heappush(instants, expiry)

    requests, retries = _window_counts(relevant, budget.window_seconds, now_value)
    exceeded = _is_exceeded(budget, requests, retries)
    return RetryBudgetReport(
        service=budget.service,
        now=now_value,
        requests=requests,
        retries=retries,
        retry_ratio=retries / requests if requests else 0.0,
        exceeded=exceeded,
        circuit=CIRCUIT_OPEN if is_open else CIRCUIT_CLOSED,
        opened_at=opened_at if is_open else None,
    )


def evaluate_retry_budgets(
    budgets: Iterable[RetryBudget], events: Iterable[RetryEvent], now: float
) -> tuple[RetryBudgetReport, ...]:
    """Evaluate several budgets against the same events, ordered by service name.

    Raises :class:`ValueError` when two budgets name the same service.
    """
    if isinstance(budgets, (str, bytes)) or not isinstance(budgets, Iterable):
        raise TypeError("budgets must be an iterable of RetryBudget")
    ordered = list(budgets)
    for budget in ordered:
        if not isinstance(budget, RetryBudget):
            raise TypeError("budgets must contain only RetryBudget records")
    services = [budget.service for budget in ordered]
    if len(set(services)) != len(services):
        raise ValueError("duplicate service in budgets")
    materialised = list(events)
    reports = [evaluate_retry_budget(budget, materialised, now) for budget in ordered]
    return tuple(sorted(reports, key=lambda report: report.service))
