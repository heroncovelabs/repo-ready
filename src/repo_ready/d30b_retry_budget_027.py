"""Track sliding-window retry ratios against per-service error budgets.

Pure standard library (variant d30b-027).  Callers describe each service's
budget with :class:`ServiceBudget` and feed call attempts as
:class:`RetryRecord` values.  :func:`evaluate_retry_budgets` replays the
records in time order and returns one :class:`CircuitState` per budget.

Circuit rules, evaluated at every distinct record timestamp and at ``now``:

- a ``closed`` circuit opens when the window holds at least
  ``min_samples`` attempts and its retry ratio is strictly greater than
  ``max_retry_ratio``; ``opened_at`` is set to that timestamp;
- an ``open`` circuit closes once ``cooldown_seconds`` have elapsed since
  ``opened_at`` and the window is back within budget (the ratio is at most
  ``max_retry_ratio``, or fewer than ``min_samples`` attempts remain).

The window for time ``t`` holds the attempts with ``t - window_seconds <
timestamp <= t``.  Records later than ``now`` are ignored.  The output is
sorted by service name, so the result is deterministic.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CircuitState",
    "RetryRecord",
    "ServiceBudget",
    "evaluate_retry_budgets",
]

CLOSED = "closed"
OPEN = "open"


def _check_service(value: object) -> str:
    if type(value) is not str:
        raise TypeError(f"service must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("service must be a non-empty string")
    return value


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_positive(name: str, value: object) -> float:
    number = _check_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be greater than 0")
    return number


def _check_non_negative(name: str, value: object) -> float:
    number = _check_number(name, value)
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def _check_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget of one service.

    ``window_seconds`` is the sliding window length, ``max_retry_ratio`` the
    largest allowed share of retries in that window (within ``(0, 1]``),
    ``min_samples`` the number of attempts needed before the budget is
    enforced, and ``cooldown_seconds`` how long an open circuit stays open.
    """

    service: str
    window_seconds: float
    max_retry_ratio: float
    min_samples: int = 1
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "service", _check_service(self.service))
        object.__setattr__(
            self, "window_seconds", _check_positive("window_seconds", self.window_seconds)
        )
        ratio = _check_positive("max_retry_ratio", self.max_retry_ratio)
        if ratio > 1:
            raise ValueError("max_retry_ratio must be at most 1")
        object.__setattr__(self, "max_retry_ratio", ratio)
        if type(self.min_samples) is not int:
            raise TypeError(
                f"min_samples must be an int, got {type(self.min_samples).__name__}"
            )
        if self.min_samples < 1:
            raise ValueError("min_samples must be at least 1")
        object.__setattr__(
            self,
            "cooldown_seconds",
            _check_non_negative("cooldown_seconds", self.cooldown_seconds),
        )


@dataclass(frozen=True)
class RetryRecord:
    """One call attempt; ``is_retry`` is true when it retried an earlier call."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "service", _check_service(self.service))
        object.__setattr__(
            self, "timestamp", _check_number("timestamp", self.timestamp)
        )
        object.__setattr__(self, "is_retry", _check_bool("is_retry", self.is_retry))


@dataclass(frozen=True)
class CircuitState:
    """Circuit status of one service at ``now``.

    ``retry_ratio`` and ``samples`` describe the window at ``now``;
    ``opened_at`` is the timestamp of the last opening (``None`` if the
    circuit never opened or has closed); ``trips`` counts closed-to-open
    transitions over the whole replay.
    """

    service: str
    state: str
    retry_ratio: float
    samples: int
    opened_at: float | None
    trips: int


def _as_list(name: str, values: object) -> list:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of objects, not a string")
    try:
        return list(values)  # type: ignore[call-overload]
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable") from exc


def evaluate_retry_budgets(
    budgets: Iterable[ServiceBudget],
    records: Iterable[RetryRecord],
    now: float,
) -> list[CircuitState]:
    """Replay ``records`` against ``budgets`` and report each circuit at ``now``.

    Raises :class:`TypeError` for wrongly typed arguments and
    :class:`ValueError` for duplicate budgets, records of a service with no
    budget, or a non-finite ``now``.
    """
    budget_list = _as_list("budgets", budgets)
    record_list = _as_list("records", records)
    now_value = _check_number("now", now)

    by_service: dict[str, ServiceBudget] = {}
    for budget in budget_list:
        if not isinstance(budget, ServiceBudget):
            raise TypeError(
                f"budgets must contain ServiceBudget, got {type(budget).__name__}"
            )
        if budget.service in by_service:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        by_service[budget.service] = budget

    grouped: dict[str, list[RetryRecord]] = {name: [] for name in by_service}
    for record in record_list:
        if not isinstance(record, RetryRecord):
            raise TypeError(
                f"records must contain RetryRecord, got {type(record).__name__}"
            )
        if record.service not in by_service:
            raise ValueError(f"record for service {record.service!r} has no budget")
        if record.timestamp <= now_value:
            grouped[record.service].append(record)

    return [
        _replay(by_service[name], grouped[name], now_value)
        for name in sorted(by_service)
    ]


def _replay(budget: ServiceBudget, records: list[RetryRecord], now: float) -> CircuitState:
    records.sort(key=lambda r: (r.timestamp, r.is_retry))
    window: deque[RetryRecord] = deque()
    retries = 0
    state = CLOSED
    opened_at: float | None = None
    trips = 0

    times = sorted({r.timestamp for r in records} | {now})
    index = 0
    for moment in times:
        while index < len(records) and records[index].timestamp == moment:
            window.append(records[index])
            retries += records[index].is_retry
            index += 1
        cutoff = moment - budget.window_seconds
        while window and window[0].timestamp <= cutoff:
            retries -= window.popleft().is_retry

        samples = len(window)
        ratio = retries / samples if samples else 0.0
        enough = samples >= budget.min_samples
        if state == CLOSED:
            if enough and ratio > budget.max_retry_ratio:
                state = OPEN
                opened_at = moment
                trips += 1
        elif (
            moment - opened_at >= budget.cooldown_seconds  # type: ignore[operator]
            and (not enough or ratio <= budget.max_retry_ratio)
        ):
            state = CLOSED
            opened_at = None

    samples = len(window)
    ratio = retries / samples if samples else 0.0
    return CircuitState(
        service=budget.service,
        state=state,
        retry_ratio=ratio,
        samples=samples,
        opened_at=opened_at,
        trips=trips,
    )
