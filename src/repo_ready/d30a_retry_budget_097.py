"""Sliding-window retry budget tracking with deterministic circuit transitions.

A service's retry budget caps the fraction of its requests that may be retries
within a trailing time window.  :func:`window_stats` computes the retry ratio
of the records that fall inside ``(now - window_seconds, now]``.
:func:`evaluate_circuit` advances a per-service circuit breaker:

* ``CLOSED`` opens when the window holds at least ``min_requests`` requests and
  the retry ratio exceeds ``retry_budget``.
* ``OPEN`` moves to ``HALF_OPEN`` once ``cooldown_seconds`` have elapsed since
  it opened.
* ``HALF_OPEN`` closes when the window is within budget, otherwise it reopens.

Time is an integer count of seconds supplied by the caller, so results depend
only on the inputs.  Records are sorted into a canonical order, so the order of
the input does not change the result.  Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

__all__ = [
    "CircuitSnapshot",
    "CircuitState",
    "RetryRecord",
    "ServiceBudget",
    "WindowStats",
    "evaluate_circuit",
    "sort_records",
    "window_stats",
]


class CircuitState(str, Enum):
    """Circuit breaker state for one service."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


def _check_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_ratio(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    try:
        ratio = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range") from exc
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError(f"{name} must be a finite ratio in [0, 1], got {value}")
    return ratio


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget settings for one service."""

    service: str
    retry_budget: float
    window_seconds: int
    min_requests: int = 1
    cooldown_seconds: int = 0

    def __post_init__(self) -> None:
        _check_str("service", self.service)
        object.__setattr__(self, "retry_budget", _check_ratio("retry_budget", self.retry_budget))
        _check_int("window_seconds", self.window_seconds, 1)
        _check_int("min_requests", self.min_requests, 1)
        _check_int("cooldown_seconds", self.cooldown_seconds, 0)


@dataclass(frozen=True)
class RetryRecord:
    """One observed request for a service."""

    timestamp: int
    service: str
    is_retry: bool

    def __post_init__(self) -> None:
        _check_int("timestamp", self.timestamp, 0)
        _check_str("service", self.service)
        if not isinstance(self.is_retry, bool):
            raise TypeError(f"is_retry must be a bool, got {type(self.is_retry).__name__}")


@dataclass(frozen=True)
class WindowStats:
    """Request and retry counts for one service inside one window."""

    service: str
    now: int
    total: int
    retries: int
    retry_ratio: float


@dataclass(frozen=True)
class CircuitSnapshot:
    """Circuit state for one service at time ``now``."""

    service: str
    now: int
    state: CircuitState
    opened_at: int | None
    stats: WindowStats


def _check_records(records: object) -> tuple[RetryRecord, ...]:
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"records must be a list or tuple, got {type(records).__name__}")
    for index, record in enumerate(records):
        if not isinstance(record, RetryRecord):
            raise TypeError(f"records[{index}] must be a RetryRecord, got {type(record).__name__}")
    return tuple(records)


def _check_budget(budget: object) -> ServiceBudget:
    if not isinstance(budget, ServiceBudget):
        raise TypeError(f"budget must be a ServiceBudget, got {type(budget).__name__}")
    return budget


def _check_now(now: object) -> int:
    return _check_int("now", now, 0)


def sort_records(records: Sequence[RetryRecord]) -> tuple[RetryRecord, ...]:
    """Return records in canonical order: timestamp, service, then is_retry."""
    checked = _check_records(records)
    return tuple(sorted(checked, key=lambda r: (r.timestamp, r.service, r.is_retry)))


def window_stats(
    records: Sequence[RetryRecord], budget: ServiceBudget, now: int
) -> WindowStats:
    """Count retries for ``budget.service`` in ``(now - window_seconds, now]``.

    Records for other services are ignored.  A record timestamped after ``now``
    is rejected, because it cannot belong to a window that ends at ``now``.
    The retry ratio is ``0.0`` when the window is empty.
    """
    checked = _check_records(records)
    _check_budget(budget)
    _check_now(now)
    start = now - budget.window_seconds
    total = 0
    retries = 0
    for record in checked:
        if record.timestamp > now:
            raise ValueError(
                f"record timestamp {record.timestamp} is after now={now}"
            )
        if record.service != budget.service:
            continue
        if record.timestamp <= start:
            continue
        total += 1
        if record.is_retry:
            retries += 1
    ratio = retries / total if total else 0.0
    return WindowStats(
        service=budget.service,
        now=now,
        total=total,
        retries=retries,
        retry_ratio=ratio,
    )


def evaluate_circuit(
    records: Sequence[RetryRecord],
    budget: ServiceBudget,
    now: int,
    previous: CircuitSnapshot | None = None,
) -> CircuitSnapshot:
    """Advance the circuit for ``budget.service`` to time ``now``.

    ``previous`` is the snapshot from an earlier evaluation of the same service,
    or ``None`` for a fresh circuit, which starts ``CLOSED``.  Time must not go
    backwards relative to ``previous``.
    """
    stats = window_stats(records, budget, now)
    if previous is None:
        state = CircuitState.CLOSED
        opened_at = None
    else:
        if not isinstance(previous, CircuitSnapshot):
            raise TypeError(
                f"previous must be a CircuitSnapshot or None, got {type(previous).__name__}"
            )
        if previous.service != budget.service:
            raise ValueError(
                f"previous snapshot is for {previous.service!r}, not {budget.service!r}"
            )
        if now < previous.now:
            raise ValueError(f"now={now} is before previous evaluation at {previous.now}")
        state = previous.state
        opened_at = previous.opened_at

    within_budget = stats.retry_ratio <= budget.retry_budget
    if state is CircuitState.CLOSED:
        if stats.total >= budget.min_requests and not within_budget:
            state, opened_at = CircuitState.OPEN, now
    elif state is CircuitState.OPEN:
        if opened_at is None:
            raise ValueError("OPEN circuit has no opened_at")
        if now - opened_at >= budget.cooldown_seconds:
            state = CircuitState.HALF_OPEN
    elif state is CircuitState.HALF_OPEN:
        if within_budget:
            state, opened_at = CircuitState.CLOSED, None
        else:
            state, opened_at = CircuitState.OPEN, now

    return CircuitSnapshot(
        service=budget.service,
        now=now,
        state=state,
        opened_at=opened_at,
        stats=stats,
    )
