"""Track sliding-window retry ratios against per-service retry budgets (d30a-207).

Pure standard library.  :func:`evaluate_retry_budgets` replays request attempts
against one :class:`RetryBudget` per service.  All times are whole seconds.

- The window at time ``t`` holds the attempts in ``(t - window_seconds, t]``.
- The retry ratio is retries divided by all attempts (retries included).
- A closed circuit opens when the window holds at least ``min_requests``
  attempts and the ratio is greater than ``max_retry_ratio``.
- An open circuit closes, with an empty window, ``cooldown_seconds`` after it
  opened.  Attempts made while it is open are counted as rejected only.

Attempts sharing a service and timestamp are applied together before the ratio
is checked, so the result does not depend on the input order.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import groupby

__all__ = [
    "VARIANT",
    "RetryBudget",
    "RetryBudgetError",
    "RetryEvent",
    "ServiceReport",
    "Transition",
    "evaluate_retry_budgets",
]

VARIANT = "d30a-207"

_EVENT_KEYS = frozenset({"service", "timestamp", "is_retry"})


class RetryBudgetError(ValueError):
    """A budget, event or argument is malformed."""


def _check_service(value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise RetryBudgetError(
            f"service must be a non-empty string without surrounding whitespace, got {value!r}"
        )


def _check_int(value: object, field: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RetryBudgetError(f"{field} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class RetryBudget:
    """The retry budget of one service."""

    service: str
    max_retry_ratio: float
    window_seconds: int
    cooldown_seconds: int
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        # The chained comparison is false for NaN and rejects infinities.
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 <= ratio <= 1:
            raise RetryBudgetError(f"max_retry_ratio must be a number from 0 to 1, got {ratio!r}")
        _check_int(self.window_seconds, "window_seconds", 1)
        _check_int(self.cooldown_seconds, "cooldown_seconds", 1)
        _check_int(self.min_requests, "min_requests", 1)


@dataclass(frozen=True)
class RetryEvent:
    """One request attempt; ``is_retry`` marks a repeat of an earlier attempt."""

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int(self.timestamp, "timestamp", 0)
        if not isinstance(self.is_retry, bool):
            raise RetryBudgetError(f"is_retry must be a bool, got {self.is_retry!r}")


@dataclass(frozen=True)
class Transition:
    """A circuit state change, with the window counts right after it."""

    timestamp: int
    state: str
    attempts: int
    retries: int


@dataclass(frozen=True)
class ServiceReport:
    """The state of one service at the evaluation time."""

    service: str
    state: str
    attempts: int
    retries: int
    retry_ratio: float
    rejected: int
    transitions: tuple[Transition, ...]


def _event(record: object) -> RetryEvent:
    if isinstance(record, RetryEvent):
        return record
    if not isinstance(record, Mapping) or set(record) != _EVENT_KEYS:
        raise RetryBudgetError(
            f"event must be a RetryEvent or a mapping with keys {sorted(_EVENT_KEYS)}, "
            f"got {record!r}"
        )
    return RetryEvent(record["service"], record["timestamp"], record["is_retry"])


def _replay(budget: RetryBudget, events: list[RetryEvent], now: int) -> ServiceReport:
    window: deque[tuple[int, int, int]] = deque()  # (timestamp, attempts, retries)
    transitions: list[Transition] = []
    opened_at: int | None = None
    attempts = retries = rejected = 0

    def advance(time: int) -> None:
        nonlocal opened_at, attempts, retries
        if opened_at is not None and time >= opened_at + budget.cooldown_seconds:
            transitions.append(Transition(opened_at + budget.cooldown_seconds, "closed", 0, 0))
            opened_at = None
            window.clear()
            attempts = retries = 0
        while window and window[0][0] <= time - budget.window_seconds:
            _, old_attempts, old_retries = window.popleft()
            attempts -= old_attempts
            retries -= old_retries

    for timestamp, group in groupby(events, key=lambda e: e.timestamp):
        batch = list(group)
        advance(timestamp)
        if opened_at is not None:
            rejected += len(batch)
            continue
        batch_retries = sum(e.is_retry for e in batch)
        window.append((timestamp, len(batch), batch_retries))
        attempts += len(batch)
        retries += batch_retries
        if attempts >= budget.min_requests and retries / attempts > budget.max_retry_ratio:
            opened_at = timestamp
            transitions.append(Transition(timestamp, "open", attempts, retries))

    advance(now)
    return ServiceReport(
        service=budget.service,
        state="closed" if opened_at is None else "open",
        attempts=attempts,
        retries=retries,
        retry_ratio=retries / attempts if attempts else 0.0,
        rejected=rejected,
        transitions=tuple(transitions),
    )


def evaluate_retry_budgets(
    events: Iterable[RetryEvent | Mapping[str, object]],
    budgets: Iterable[RetryBudget],
    *,
    now: int | None = None,
) -> list[ServiceReport]:
    """Return one report per budget, ordered by service name.

    Events may be given in any order.  ``now`` is the evaluation time and
    defaults to the latest event timestamp of all services.

    Raises :class:`RetryBudgetError` for a malformed event or budget, a
    duplicate budget, an event of a service without a budget, or a ``now``
    that is earlier than an event.
    """
    by_service: dict[str, RetryBudget] = {}
    for budget in budgets:
        if not isinstance(budget, RetryBudget):
            raise RetryBudgetError(f"budget must be a RetryBudget, got {budget!r}")
        if budget.service in by_service:
            raise RetryBudgetError(f"duplicate budget for service {budget.service!r}")
        by_service[budget.service] = budget

    grouped: dict[str, list[RetryEvent]] = {service: [] for service in by_service}
    latest = 0
    for record in events:
        event = _event(record)
        if event.service not in grouped:
            raise RetryBudgetError(f"no budget for service {event.service!r}")
        grouped[event.service].append(event)
        latest = max(latest, event.timestamp)

    if now is None:
        now = latest
    else:
        _check_int(now, "now", latest)

    return [
        _replay(by_service[service], sorted(grouped[service], key=lambda e: e.timestamp), now)
        for service in sorted(by_service)
    ]
