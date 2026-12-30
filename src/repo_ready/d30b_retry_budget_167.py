"""Sliding-window retry budgets with deterministic circuit transitions.

Each service gets a :class:`RetryBudget`: a window length in seconds, the
largest tolerated fraction of retried requests inside that window, and the
minimum number of requests needed before the circuit may open.

``evaluate_retry_budgets`` replays :class:`RetryEvent` records in timestamp
order.  After all events sharing a timestamp ``t`` are applied, every service
is checked (in service-name order) against the window ``(t - window_s, t]``:

* a closed circuit opens when the window holds at least ``min_requests``
  requests and the retry ratio is strictly greater than ``max_retry_ratio``;
* an open circuit closes as soon as either condition no longer holds.

Ratios are compared as exact fractions, so a ratio equal to the budget never
opens the circuit.  Results never depend on the order of the input records.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

CircuitState = Literal["closed", "open"]

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_EVENT_KEYS = frozenset({"service", "timestamp", "retry"})


def _check_service(value: object) -> str:
    if not isinstance(value, str) or not _SERVICE_RE.fullmatch(value):
        raise ValueError(f"service must match {_SERVICE_RE.pattern!r}, got {value!r}")
    return value


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class RetryBudget:
    """Error budget for one service."""

    service: str
    window_s: int
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("window_s", self.window_s, 1)
        _check_int("min_requests", self.min_requests, 1)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError(f"max_retry_ratio must be a number, got {ratio!r}")
        if not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError(f"max_retry_ratio must be within [0, 1], got {ratio!r}")


@dataclass(frozen=True)
class RetryEvent:
    """One request to ``service`` at ``timestamp`` seconds; ``retry`` marks a retry."""

    service: str
    timestamp: int
    retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.retry, bool):
            raise ValueError(f"retry must be a boolean, got {self.retry!r}")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change caused by the window ending at ``timestamp``."""

    timestamp: int
    service: str
    state: CircuitState
    requests: int
    retries: int


@dataclass(frozen=True)
class ServiceStatus:
    """Window totals and circuit state for one service at the evaluation end."""

    service: str
    requests: int
    retries: int
    retry_ratio: float
    state: CircuitState


@dataclass(frozen=True)
class RetryBudgetReport:
    """Final per-service status (sorted by service) and every transition in order."""

    services: tuple[ServiceStatus, ...]
    transitions: tuple[CircuitTransition, ...]

    @property
    def open_services(self) -> tuple[str, ...]:
        """Names of services whose circuit is open at the evaluation end."""
        return tuple(s.service for s in self.services if s.state == "open")


def parse_retry_events(records: Iterable[Mapping[str, Any]]) -> list[RetryEvent]:
    """Convert mappings with exactly ``service``, ``timestamp`` and ``retry`` keys."""
    events = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {type(record).__name__}")
        keys = set(record)
        if missing := sorted(_EVENT_KEYS - keys):
            raise ValueError(f"record {index} is missing keys {missing}")
        if unknown := sorted(map(repr, keys - _EVENT_KEYS)):
            raise ValueError(f"record {index} has unknown keys {unknown}")
        try:
            events.append(RetryEvent(record["service"], record["timestamp"], record["retry"]))
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from None
    return events


class _Window:
    def __init__(self, budget: RetryBudget) -> None:
        self.budget = budget
        self.limit = Fraction(str(budget.max_retry_ratio))
        self.entries: deque[tuple[int, bool]] = deque()
        self.retries = 0
        self.state: CircuitState = "closed"

    def add(self, event: RetryEvent) -> None:
        self.entries.append((event.timestamp, event.retry))
        self.retries += event.retry

    def advance(self, now: int) -> None:
        start = now - self.budget.window_s
        while self.entries and self.entries[0][0] <= start:
            _, retry = self.entries.popleft()
            self.retries -= retry

    def breached(self) -> bool:
        requests = len(self.entries)
        return requests >= self.budget.min_requests and Fraction(self.retries, requests) > self.limit


def evaluate_retry_budgets(
    events: Iterable[RetryEvent],
    budgets: Iterable[RetryBudget],
    *,
    now: int | None = None,
) -> RetryBudgetReport:
    """Replay ``events`` against ``budgets`` and report circuit transitions.

    ``now`` adds a final evaluation point (default: the latest event timestamp,
    or ``0`` without events) and must not precede any event.  Every event must
    belong to a budgeted service, and each service may have only one budget.
    """
    windows: dict[str, _Window] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise ValueError(f"budgets must be RetryBudget instances, got {budget!r}")
        if budget.service in windows:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        windows[budget.service] = _Window(budget)

    by_time: dict[int, list[RetryEvent]] = {}
    for event in events:
        if not isinstance(event, RetryEvent):
            raise ValueError(f"events must be RetryEvent instances, got {event!r}")
        if event.service not in windows:
            raise ValueError(f"no budget for service {event.service!r}")
        by_time.setdefault(event.timestamp, []).append(event)

    latest = max(by_time, default=0)
    if now is None:
        now = latest
    _check_int("now", now, 0)
    if now < latest:
        raise ValueError(f"now ({now}) precedes the latest event ({latest})")

    ordered = sorted(windows.values(), key=lambda w: w.budget.service)
    transitions: list[CircuitTransition] = []
    for timestamp in sorted({*by_time, now}):
        for event in by_time.get(timestamp, ()):
            windows[event.service].add(event)
        for window in ordered:
            window.advance(timestamp)
            state: CircuitState = "open" if window.breached() else "closed"
            if state != window.state:
                window.state = state
                transitions.append(
                    CircuitTransition(
                        timestamp=timestamp,
                        service=window.budget.service,
                        state=state,
                        requests=len(window.entries),
                        retries=window.retries,
                    )
                )

    services = tuple(
        ServiceStatus(
            service=w.budget.service,
            requests=len(w.entries),
            retries=w.retries,
            retry_ratio=w.retries / len(w.entries) if w.entries else 0.0,
            state=w.state,
        )
        for w in ordered
    )
    return RetryBudgetReport(services=services, transitions=tuple(transitions))
