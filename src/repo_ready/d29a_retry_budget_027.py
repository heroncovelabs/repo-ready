"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library (variant d29a-027).  Each service has a
:class:`ServiceBudget` that allows at most ``budget_ratio`` of the requests in
a sliding window of ``window_seconds`` to be retries.  A
:class:`RetryBudgetTracker` replays :class:`RequestRecord` observations and
drives a per-service circuit through these transitions:

- ``closed`` -> ``open``: at least ``min_requests`` requests are in the window
  and the retry ratio exceeds ``budget_ratio``; the circuit opens at the
  timestamp of the request that crossed the budget.
- ``open`` -> ``half_open``: ``cooldown_seconds`` have passed since opening.
- ``half_open`` -> ``closed``: the next request is not a retry; the window is
  cleared so the service starts fresh.
- ``half_open`` -> ``open``: the next request is a retry; the circuit reopens
  at that request's timestamp.

Timestamps are plain numbers (seconds, finite, non-negative).  Records of one
service must arrive in non-decreasing timestamp order.  :func:`evaluate_retry_budgets`
sorts a batch of records by ``(timestamp, service, retried)`` first, so its
result does not depend on input order.  Snapshots are sorted by service name.

Invalid input raises :class:`TypeError` for a wrong type and
:class:`ValueError` for a wrong value.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "CLOSED",
    "HALF_OPEN",
    "OPEN",
    "CircuitSnapshot",
    "CircuitState",
    "RequestRecord",
    "RetryBudgetTracker",
    "ServiceBudget",
    "evaluate_retry_budgets",
]

CircuitState = Literal["closed", "open", "half_open"]

CLOSED: CircuitState = "closed"
OPEN: CircuitState = "open"
HALF_OPEN: CircuitState = "half_open"


def _check_service(value: object, name: str = "service") -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check_number(value: object, name: str) -> float:
    """Return ``value`` as a finite float; reject bools, non-numbers and overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget for one service.

    ``window_seconds`` > 0 is the sliding window; ``budget_ratio`` in (0, 1] is
    the largest allowed share of retries; ``min_requests`` >= 1 is how many
    requests must be in the window before the circuit may open;
    ``cooldown_seconds`` >= 0 is how long an open circuit waits before it
    turns half-open.
    """

    service: str
    window_seconds: float
    budget_ratio: float
    min_requests: int = 1
    cooldown_seconds: float = 30.0

    def __post_init__(self) -> None:
        _check_service(self.service)
        window = _check_number(self.window_seconds, "window_seconds")
        if window <= 0:
            raise ValueError("window_seconds must be > 0")
        ratio = _check_number(self.budget_ratio, "budget_ratio")
        if not 0 < ratio <= 1:
            raise ValueError("budget_ratio must be in (0, 1]")
        minimum = _check_int(self.min_requests, "min_requests", 1)
        cooldown = _check_number(self.cooldown_seconds, "cooldown_seconds")
        if cooldown < 0:
            raise ValueError("cooldown_seconds must be >= 0")
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "budget_ratio", ratio)
        object.__setattr__(self, "min_requests", minimum)
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class RequestRecord:
    """One observed request: its service, timestamp and whether it was a retry."""

    service: str
    timestamp: float
    retried: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        timestamp = _check_number(self.timestamp, "timestamp")
        if timestamp < 0:
            raise ValueError("timestamp must be >= 0")
        if type(self.retried) is not bool:
            raise TypeError(
                f"retried must be a bool, not {type(self.retried).__name__}"
            )
        object.__setattr__(self, "timestamp", timestamp)


@dataclass(frozen=True)
class CircuitSnapshot:
    """State of one service's circuit and window at a given time."""

    service: str
    state: CircuitState
    requests: int
    retries: int
    retry_ratio: float
    opened_at: float | None


class _Lane:
    """Mutable per-service tracking state."""

    __slots__ = ("events", "state", "opened_at", "last_timestamp")

    def __init__(self) -> None:
        self.events: deque[tuple[float, bool]] = deque()
        self.state: CircuitState = CLOSED
        self.opened_at: float | None = None
        self.last_timestamp: float | None = None


class RetryBudgetTracker:
    """Track retry ratios and circuit state for a set of services."""

    def __init__(self, budgets: Iterable[ServiceBudget]) -> None:
        if isinstance(budgets, (str, bytes)) or not isinstance(budgets, Iterable):
            raise TypeError("budgets must be an iterable of ServiceBudget")
        self._budgets: dict[str, ServiceBudget] = {}
        for budget in budgets:
            if not isinstance(budget, ServiceBudget):
                raise TypeError(
                    f"budgets must contain ServiceBudget, not {type(budget).__name__}"
                )
            if budget.service in self._budgets:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._budgets[budget.service] = budget
        self._lanes: dict[str, _Lane] = {name: _Lane() for name in self._budgets}

    def _lane(self, service: object) -> tuple[ServiceBudget, _Lane]:
        name = _check_service(service)
        if name not in self._budgets:
            raise ValueError(f"no budget configured for service {name!r}")
        return self._budgets[name], self._lanes[name]

    @staticmethod
    def _expire(budget: ServiceBudget, lane: _Lane, now: float) -> None:
        """Drop events outside the window and move open -> half_open when cooled."""
        cutoff = now - budget.window_seconds
        while lane.events and lane.events[0][0] <= cutoff:
            lane.events.popleft()
        if (
            lane.state == OPEN
            and lane.opened_at is not None
            and now - lane.opened_at >= budget.cooldown_seconds
        ):
            lane.state = HALF_OPEN

    def record(self, service: str, timestamp: float, retried: bool) -> CircuitState:
        """Record one request and return the circuit state after it."""
        observation = RequestRecord(service, timestamp, retried)
        budget, lane = self._lane(observation.service)
        now = observation.timestamp
        if lane.last_timestamp is not None and now < lane.last_timestamp:
            raise ValueError(
                f"timestamp {now} for {observation.service!r} is before "
                f"the previous record at {lane.last_timestamp}"
            )
        lane.last_timestamp = now
        self._expire(budget, lane, now)

        if lane.state == HALF_OPEN:
            if observation.retried:
                lane.state = OPEN
                lane.opened_at = now
                lane.events.append((now, True))
            else:
                lane.state = CLOSED
                lane.opened_at = None
                lane.events.clear()
            return lane.state

        lane.events.append((now, observation.retried))
        if lane.state == CLOSED:
            requests = len(lane.events)
            retries = sum(1 for _, was_retry in lane.events if was_retry)
            if requests >= budget.min_requests and retries / requests > budget.budget_ratio:
                lane.state = OPEN
                lane.opened_at = now
        return lane.state

    def state(self, service: str, now: float) -> CircuitState:
        """Return the circuit state of ``service`` at time ``now``."""
        budget, lane = self._lane(service)
        at = _check_number(now, "now")
        if at < 0:
            raise ValueError("now must be >= 0")
        if lane.last_timestamp is not None and at < lane.last_timestamp:
            raise ValueError(f"now {at} is before the last record at {lane.last_timestamp}")
        self._expire(budget, lane, at)
        return lane.state

    def snapshot(self, now: float) -> tuple[CircuitSnapshot, ...]:
        """Return the state of every configured service at ``now``, sorted by name."""
        at = _check_number(now, "now")
        if at < 0:
            raise ValueError("now must be >= 0")
        result = []
        for name in sorted(self._budgets):
            budget, lane = self._budgets[name], self._lanes[name]
            if lane.last_timestamp is not None and at < lane.last_timestamp:
                raise ValueError(
                    f"now {at} is before the last record for {name!r} at {lane.last_timestamp}"
                )
            self._expire(budget, lane, at)
            requests = len(lane.events)
            retries = sum(1 for _, was_retry in lane.events if was_retry)
            ratio = retries / requests if requests else 0.0
            result.append(
                CircuitSnapshot(
                    service=name,
                    state=lane.state,
                    requests=requests,
                    retries=retries,
                    retry_ratio=ratio,
                    opened_at=lane.opened_at,
                )
            )
        return tuple(result)


def evaluate_retry_budgets(
    budgets: Iterable[ServiceBudget],
    records: Iterable[RequestRecord],
    now: float,
) -> tuple[CircuitSnapshot, ...]:
    """Replay ``records`` in deterministic order and snapshot the result at ``now``.

    Records are sorted by ``(timestamp, service, retried)``, so input order does
    not matter.  An empty ``records`` yields closed circuits with no requests.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of RequestRecord")
    tracker = RetryBudgetTracker(budgets)
    checked: list[RequestRecord] = []
    for record in records:
        if not isinstance(record, RequestRecord):
            raise TypeError(
                f"records must contain RequestRecord, not {type(record).__name__}"
            )
        checked.append(record)
    checked.sort(key=lambda r: (r.timestamp, r.service, r.retried))
    for record in checked:
        tracker.record(record.service, record.timestamp, record.retried)
    return tracker.snapshot(now)
