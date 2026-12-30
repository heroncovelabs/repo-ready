"""Sliding-window retry budgets with deterministic circuit transitions.

Each service has a :class:`ServiceBudget`: the highest tolerated ratio of
retries to total requests (``max_retry_ratio``) and the minimum number of
requests in the window before the ratio is trusted (``min_requests``).

:func:`evaluate` replays :class:`RetryEvent` records through a sliding window
of ``window_s`` seconds.  An event at time ``t`` sees every event of the same
service with a timestamp in ``(t - window_s, t]``.  After each event the
service's circuit opens when the window holds at least ``min_requests``
requests and the retry ratio is strictly above ``max_retry_ratio``; an open
circuit closes again as soon as that condition no longer holds.  Every state
change is reported as a :class:`CircuitTransition`.

Events are processed in ``(timestamp, service, is_retry)`` order, so the
result never depends on the order the events were supplied in.
:func:`window_status` reports the window of every budgeted service at a
given instant.  Invalid values raise :class:`RetryBudgetError`.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

CIRCUIT_OPEN = "open"
CIRCUIT_CLOSED = "closed"

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


class RetryBudgetError(ValueError):
    """Raised for malformed events, budgets or windows."""


def _check_service(service: object) -> None:
    if not isinstance(service, str) or not _SERVICE_RE.fullmatch(service):
        raise RetryBudgetError(
            f"service must be 1-64 characters of [A-Za-z0-9._-] starting "
            f"with a letter or digit, got {service!r}"
        )


def _check_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RetryBudgetError(f"{name} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class RetryEvent:
    """One request to ``service`` at ``timestamp`` (whole seconds)."""

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.is_retry, bool):
            raise RetryBudgetError(f"is_retry must be a bool, got {self.is_retry!r}")


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget of one service; ``max_retry_ratio`` is in ``[0, 1)``."""

    service: str
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not math.isfinite(ratio)
            or not 0 <= ratio < 1
        ):
            raise RetryBudgetError(
                f"max_retry_ratio must be a finite number in [0, 1), got {ratio!r}"
            )
        _check_int("min_requests", self.min_requests, 1)


@dataclass(frozen=True)
class CircuitTransition:
    """The circuit of ``service`` changed to ``state`` at ``timestamp``."""

    service: str
    timestamp: int
    state: str
    requests: int
    retries: int

    @property
    def retry_ratio(self) -> float:
        return self.retries / self.requests if self.requests else 0.0


@dataclass(frozen=True)
class WindowStatus:
    """Window contents of one service at an instant."""

    service: str
    requests: int
    retries: int
    circuit_open: bool

    @property
    def retry_ratio(self) -> float:
        return self.retries / self.requests if self.requests else 0.0


def parse_event(record: Mapping[str, object]) -> RetryEvent:
    """Build a :class:`RetryEvent` from a ``{service, timestamp, retry}`` mapping."""
    if not isinstance(record, Mapping):
        raise RetryBudgetError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        extra = sorted(keys - _RECORD_KEYS, key=str)
        raise RetryBudgetError(f"record keys invalid: missing={missing}, unexpected={extra}")
    return RetryEvent(record["service"], record["timestamp"], record["retry"])


def _index_budgets(budgets: Iterable[ServiceBudget]) -> dict[str, ServiceBudget]:
    indexed: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise RetryBudgetError(f"budgets must be ServiceBudget, got {budget!r}")
        if budget.service in indexed:
            raise RetryBudgetError(f"duplicate budget for service {budget.service!r}")
        indexed[budget.service] = budget
    return indexed


def _ordered_events(
    events: Iterable[RetryEvent], budgets: Mapping[str, ServiceBudget]
) -> list[RetryEvent]:
    ordered = []
    for event in events:
        if not isinstance(event, RetryEvent):
            raise RetryBudgetError(f"events must be RetryEvent, got {event!r}")
        if event.service not in budgets:
            raise RetryBudgetError(f"no budget for service {event.service!r}")
        ordered.append(event)
    ordered.sort(key=lambda event: (event.timestamp, event.service, event.is_retry))
    return ordered


def _over_budget(budget: ServiceBudget, requests: int, retries: int) -> bool:
    return requests >= budget.min_requests and retries / requests > budget.max_retry_ratio


class _Replay:
    """Sliding windows and circuit states of every budgeted service."""

    def __init__(self, budgets: Mapping[str, ServiceBudget], window_s: int) -> None:
        self.budgets = budgets
        self.window_s = window_s
        self.windows: dict[str, deque[RetryEvent]] = {name: deque() for name in budgets}
        self.retries = dict.fromkeys(budgets, 0)
        self.open = dict.fromkeys(budgets, False)

    def evict(self, service: str, now: int) -> None:
        window = self.windows[service]
        while window and window[0].timestamp <= now - self.window_s:
            self.retries[service] -= window.popleft().is_retry

    def add(self, event: RetryEvent) -> CircuitTransition | None:
        service = event.service
        self.evict(service, event.timestamp)
        self.windows[service].append(event)
        self.retries[service] += event.is_retry
        requests = len(self.windows[service])
        retries = self.retries[service]
        should_open = _over_budget(self.budgets[service], requests, retries)
        if should_open == self.open[service]:
            return None
        self.open[service] = should_open
        state = CIRCUIT_OPEN if should_open else CIRCUIT_CLOSED
        return CircuitTransition(service, event.timestamp, state, requests, retries)


def evaluate(
    events: Iterable[RetryEvent], budgets: Iterable[ServiceBudget], window_s: int
) -> tuple[CircuitTransition, ...]:
    """Return every circuit transition produced by replaying ``events``."""
    _check_int("window_s", window_s, 1)
    indexed = _index_budgets(budgets)
    replay = _Replay(indexed, window_s)
    transitions = []
    for event in _ordered_events(events, indexed):
        transition = replay.add(event)
        if transition is not None:
            transitions.append(transition)
    return tuple(transitions)


def window_status(
    events: Iterable[RetryEvent], budgets: Iterable[ServiceBudget], window_s: int, now: int
) -> tuple[WindowStatus, ...]:
    """Return the window of every budgeted service at ``now``, sorted by service.

    Only events with ``timestamp <= now`` are replayed; ``circuit_open`` is the
    state left by the last of them, and requests/retries count the events in
    ``(now - window_s, now]``.
    """
    _check_int("window_s", window_s, 1)
    _check_int("now", now, 0)
    indexed = _index_budgets(budgets)
    replay = _Replay(indexed, window_s)
    for event in _ordered_events(events, indexed):
        if event.timestamp > now:
            break
        replay.add(event)
    statuses = []
    for service in sorted(indexed):
        replay.evict(service, now)
        statuses.append(
            WindowStatus(
                service,
                len(replay.windows[service]),
                replay.retries[service],
                replay.open[service],
            )
        )
    return tuple(statuses)
