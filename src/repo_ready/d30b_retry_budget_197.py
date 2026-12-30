"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each service has an :class:`ErrorBudget`: the largest fraction of requests in
the sliding window that may be retries (``max_retry_ratio``) and the number of
requests the window must hold before the ratio is trusted (``min_requests``).

:func:`evaluate_retry_budgets` replays :class:`RetryEvent` records in
timestamp order.  The window ending at time ``t`` holds the events with
``t - window_s < timestamp <= t``.  All events sharing a timestamp are applied
together before the circuit is evaluated, so the result never depends on the
order of the input.  A closed circuit opens when the window holds at least
``min_requests`` requests and the retry ratio exceeds the budget; an open
circuit closes again once either condition no longer holds.

Records from untrusted sources can be validated with :func:`parse_event`.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

STATE_CLOSED = "closed"
STATE_OPEN = "open"

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_EVENT_KEYS = frozenset({"service", "timestamp", "retry"})


class RetryBudgetError(ValueError):
    """Raised for malformed events, budgets or window sizes."""


def _check_service(service: object) -> str:
    if not isinstance(service, str) or not _SERVICE_RE.fullmatch(service):
        raise RetryBudgetError(f"invalid service name: {service!r}")
    return service


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryBudgetError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise RetryBudgetError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class RetryEvent:
    """One request to ``service`` at integer second ``timestamp``."""

    service: str
    timestamp: int
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.retry, bool):
            raise RetryBudgetError(f"retry must be a bool, got {self.retry!r}")


@dataclass(frozen=True)
class ErrorBudget:
    """Retry allowance for one service."""

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise RetryBudgetError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise RetryBudgetError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")
        _check_int("min_requests", self.min_requests, 1)


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state, with the window counts that caused it."""

    service: str
    timestamp: int
    state: str
    requests: int
    retries: int
    ratio: float


@dataclass(frozen=True)
class ServiceWindow:
    """Final window counts and circuit state for one service."""

    service: str
    requests: int
    retries: int
    ratio: float
    state: str


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions ordered by ``(timestamp, service)``; services sorted by name."""

    transitions: tuple[CircuitTransition, ...]
    services: tuple[ServiceWindow, ...]


def parse_event(record: object) -> RetryEvent:
    """Build a :class:`RetryEvent` from a mapping with exactly the event keys."""
    if not isinstance(record, Mapping):
        raise RetryBudgetError(f"event record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _EVENT_KEYS:
        missing = sorted(_EVENT_KEYS - keys)
        extra = sorted(map(repr, keys - _EVENT_KEYS))
        raise RetryBudgetError(f"event record keys invalid: missing={missing} extra={extra}")
    return RetryEvent(record["service"], record["timestamp"], record["retry"])


def _ratio(requests: int, retries: int) -> float:
    return retries / requests if requests else 0.0


class _Tracker:
    def __init__(self, budget: ErrorBudget) -> None:
        self.budget = budget
        self.window: deque[tuple[int, bool]] = deque()
        self.retries = 0
        self.state = STATE_CLOSED

    def add(self, event: RetryEvent) -> None:
        self.window.append((event.timestamp, event.retry))
        self.retries += event.retry

    def evict(self, cutoff: int) -> None:
        while self.window and self.window[0][0] <= cutoff:
            _, retry = self.window.popleft()
            self.retries -= retry

    def evaluate(self, timestamp: int) -> CircuitTransition | None:
        requests = len(self.window)
        ratio = _ratio(requests, self.retries)
        over = requests >= self.budget.min_requests and ratio > self.budget.max_retry_ratio
        state = STATE_OPEN if over else STATE_CLOSED
        if state == self.state:
            return None
        self.state = state
        return CircuitTransition(
            self.budget.service, timestamp, state, requests, self.retries, ratio
        )

    def snapshot(self) -> ServiceWindow:
        requests = len(self.window)
        return ServiceWindow(
            self.budget.service,
            requests,
            self.retries,
            _ratio(requests, self.retries),
            self.state,
        )


def evaluate_retry_budgets(
    events: Iterable[RetryEvent],
    budgets: Iterable[ErrorBudget],
    window_s: int,
) -> RetryBudgetReport:
    """Replay ``events`` against per-service ``budgets`` over a ``window_s`` window.

    Every event's service must have exactly one budget.  The final window of
    each service ends at the last event timestamp seen for any service.
    """
    _check_int("window_s", window_s, 1)
    trackers: dict[str, _Tracker] = {}
    for budget in budgets:
        if not isinstance(budget, ErrorBudget):
            raise RetryBudgetError(f"budget must be an ErrorBudget, got {budget!r}")
        if budget.service in trackers:
            raise RetryBudgetError(f"duplicate budget for service {budget.service!r}")
        trackers[budget.service] = _Tracker(budget)

    by_time: dict[int, list[RetryEvent]] = {}
    for event in events:
        if not isinstance(event, RetryEvent):
            raise RetryBudgetError(f"event must be a RetryEvent, got {event!r}")
        if event.service not in trackers:
            raise RetryBudgetError(f"no budget for service {event.service!r}")
        by_time.setdefault(event.timestamp, []).append(event)

    ordered = [trackers[name] for name in sorted(trackers)]
    transitions: list[CircuitTransition] = []
    for timestamp in sorted(by_time):
        for event in by_time[timestamp]:
            trackers[event.service].add(event)
        for tracker in ordered:
            tracker.evict(timestamp - window_s)
            transition = tracker.evaluate(timestamp)
            if transition is not None:
                transitions.append(transition)

    return RetryBudgetReport(
        transitions=tuple(transitions),
        services=tuple(tracker.snapshot() for tracker in ordered),
    )
