"""Sliding-window retry budget tracking with deterministic circuit states.

Each service has a :class:`ServiceBudget` that allows at most
``max_retry_ratio`` of its requests inside a trailing window of
``window_seconds``.  Attempts are :class:`Attempt` records carrying a service
name, a timestamp in seconds, and whether the attempt was a retry.

``evaluate_retry_budget`` is a pure function: for the same budgets, attempts
and ``now`` it always returns the same states.  For each budget it counts the
attempts with ``now - window_seconds < timestamp <= now``.  The circuit is
``OPEN`` when at least ``min_requests`` requests were seen in that window and
the retry ratio is strictly greater than ``max_retry_ratio``; otherwise it is
``CLOSED``.  Results are sorted by service name.

Invalid arguments raise ``ValueError``; messages never echo the offending
values.  Attempts for services without a budget are ignored.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

MAX_EXACT_INT = 2**53
DEFAULT_MIN_REQUESTS = 1


class CircuitState(str, Enum):
    """Circuit state for one service."""

    CLOSED = "closed"
    OPEN = "open"


def _check_service(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check_seconds(value: Any, name: str) -> float:
    """Return a finite float for a real number, rejecting bools and overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    if isinstance(value, int):
        if abs(value) > MAX_EXACT_INT:
            raise ValueError(f"{name} is out of range")
        return float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _check_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


def _check_min_requests(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value


@dataclass(frozen=True)
class Attempt:
    """One request attempt observed for a service.

    ``timestamp`` is in seconds on the caller's clock; ``is_retry`` is True when
    the attempt was a retry of an earlier failed request.
    """

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        object.__setattr__(self, "timestamp", _check_seconds(self.timestamp, "timestamp"))
        _check_bool(self.is_retry, "is_retry")


@dataclass(frozen=True)
class ServiceBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` must be in ``(0, 1]``, ``window_seconds`` must be a
    positive finite number, and ``min_requests`` (at least 1) is the number of
    requests required in the window before the circuit can open.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = DEFAULT_MIN_REQUESTS

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError("max_retry_ratio must be a real number")
        if isinstance(ratio, float) and not math.isfinite(ratio):
            raise ValueError("max_retry_ratio must be finite")
        if not 0 < ratio <= 1:
            raise ValueError("max_retry_ratio must be in (0, 1]")
        object.__setattr__(self, "max_retry_ratio", float(ratio))
        window = _check_seconds(self.window_seconds, "window_seconds")
        if window <= 0:
            raise ValueError("window_seconds must be positive")
        object.__setattr__(self, "window_seconds", window)
        _check_min_requests(self.min_requests, "min_requests")


@dataclass(frozen=True)
class BudgetState:
    """Evaluated retry budget state for one service at time ``now``."""

    service: str
    state: CircuitState
    total_requests: int
    retry_requests: int
    retry_ratio: float
    max_retry_ratio: float
    window_start: float
    now: float

    @property
    def is_open(self) -> bool:
        return self.state is CircuitState.OPEN


def evaluate_retry_budget(
    budgets: Sequence[ServiceBudget],
    attempts: Sequence[Attempt],
    now: Any,
) -> tuple[BudgetState, ...]:
    """Return the circuit state of every budgeted service at time ``now``.

    Raises ``ValueError`` for malformed arguments, duplicate service budgets,
    or attempts stamped after ``now``.
    """
    if not isinstance(budgets, (list, tuple)):
        raise ValueError("budgets must be a list or tuple")
    if not isinstance(attempts, (list, tuple)):
        raise ValueError("attempts must be a list or tuple")
    now_s = _check_seconds(now, "now")

    by_service: dict[str, ServiceBudget] = {}
    for budget in budgets:
        if not isinstance(budget, ServiceBudget):
            raise ValueError("budgets must contain ServiceBudget records")
        if budget.service in by_service:
            raise ValueError("duplicate service budget")
        by_service[budget.service] = budget

    totals: dict[str, int] = {name: 0 for name in by_service}
    retries: dict[str, int] = {name: 0 for name in by_service}
    for attempt in attempts:
        if not isinstance(attempt, Attempt):
            raise ValueError("attempts must contain Attempt records")
        if attempt.timestamp > now_s:
            raise ValueError("attempt timestamp is after now")
        budget = by_service.get(attempt.service)
        if budget is None:
            continue
        if attempt.timestamp <= now_s - budget.window_seconds:
            continue
        totals[attempt.service] += 1
        if attempt.is_retry:
            retries[attempt.service] += 1

    results: list[BudgetState] = []
    for name in sorted(by_service):
        budget = by_service[name]
        total = totals[name]
        retry_count = retries[name]
        ratio = retry_count / total if total else 0.0
        is_open = total >= budget.min_requests and ratio > budget.max_retry_ratio
        results.append(
            BudgetState(
                service=name,
                state=CircuitState.OPEN if is_open else CircuitState.CLOSED,
                total_requests=total,
                retry_requests=retry_count,
                retry_ratio=ratio,
                max_retry_ratio=budget.max_retry_ratio,
                window_start=now_s - budget.window_seconds,
                now=now_s,
            )
        )
    return tuple(results)


__all__ = [
    "Attempt",
    "BudgetState",
    "CircuitState",
    "ServiceBudget",
    "evaluate_retry_budget",
]
