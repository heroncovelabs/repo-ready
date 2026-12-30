"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each attempt against a service is a :class:`RetryRecord` (service name,
timestamp in seconds, and whether the attempt was a retry).  An
:class:`ErrorBudget` states how large the retry ratio may grow for one service
over a sliding window of ``window_seconds``.

* :func:`window_retry_ratio` counts the attempts of one service whose timestamp
  lies in the half-open window ``(now - window_seconds, now]``.
* :func:`replay_circuit` replays the records of one service in timestamp order
  and returns the circuit transitions.  The circuit opens at the first attempt
  where the window holds at least ``min_requests`` attempts and the retry ratio
  is strictly greater than ``max_retry_ratio``.  It closes again once
  ``cooldown_seconds`` have passed since it opened, at the first attempt
  recorded at or after that moment.

Inputs are validated strictly: wrong types, booleans used as numbers,
non-finite floats and out-of-range values raise ``TypeError`` or ``ValueError``.
Only the standard library is used, and identical input always gives identical
output.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Union

__all__ = [
    "CircuitState",
    "CircuitTransition",
    "ErrorBudget",
    "RetryRatio",
    "RetryRecord",
    "replay_circuit",
    "validate_record",
    "window_retry_ratio",
]

Number = Union[int, float]

_RECORD_KEYS = frozenset({"service", "timestamp", "is_retry"})


class CircuitState(Enum):
    """State of the circuit guarding one service."""

    CLOSED = "closed"
    OPEN = "open"


@dataclass(frozen=True)
class RetryRecord:
    """One attempt against ``service`` at ``timestamp`` seconds."""

    service: str
    timestamp: Number
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_timestamp(self.timestamp)
        _check_bool(self.is_retry, "is_retry")


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is a fraction in ``(0, 1]``, ``window_seconds`` is a
    positive number, ``min_requests`` is an integer of at least 1 and
    ``cooldown_seconds`` is a non-negative number.
    """

    service: str
    max_retry_ratio: Number
    window_seconds: Number
    min_requests: int
    cooldown_seconds: Number

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_number(self.max_retry_ratio, "max_retry_ratio")
        if not 0 < self.max_retry_ratio <= 1:
            raise ValueError("max_retry_ratio must be in the range (0, 1]")
        _check_number(self.window_seconds, "window_seconds")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be greater than 0")
        _check_int(self.min_requests, "min_requests")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")
        _check_number(self.cooldown_seconds, "cooldown_seconds")
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be non-negative")


@dataclass(frozen=True)
class RetryRatio:
    """Retry statistics of one service over one window."""

    service: str
    requests: int
    retries: int
    ratio: float


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state for ``service`` at ``timestamp``."""

    service: str
    timestamp: Number
    from_state: CircuitState
    to_state: CircuitState


def validate_record(record: Any) -> RetryRecord:
    """Return ``record`` as a :class:`RetryRecord`.

    Accepts a :class:`RetryRecord` or a mapping with exactly the keys
    ``service``, ``timestamp`` and ``is_retry``.  Any other type raises
    ``TypeError``; a mapping with missing or unknown keys, or invalid values,
    raises ``ValueError``.
    """
    if isinstance(record, RetryRecord):
        return record
    if not isinstance(record, Mapping):
        raise TypeError("retry record must be a RetryRecord or a mapping")
    keys = set(record.keys())
    if keys != _RECORD_KEYS:
        raise ValueError("retry record must have exactly the keys service, timestamp, is_retry")
    return RetryRecord(
        service=record["service"],
        timestamp=record["timestamp"],
        is_retry=record["is_retry"],
    )


def window_retry_ratio(
    records: Any,
    budget: ErrorBudget,
    now: Number,
) -> RetryRatio:
    """Return the retry ratio of ``budget.service`` in the window ending at ``now``.

    Only records of ``budget.service`` with ``now - window_seconds < timestamp
    <= now`` are counted.  Records after ``now`` are ignored.  The ratio is
    ``0.0`` when the window holds no requests.
    """
    _check_budget(budget)
    _check_timestamp(now, "now")
    parsed = _parse_records(records)
    start = now - budget.window_seconds
    requests = 0
    retries = 0
    for record in parsed:
        if record.service != budget.service:
            continue
        if not (start < record.timestamp <= now):
            continue
        requests += 1
        if record.is_retry:
            retries += 1
    ratio = retries / requests if requests else 0.0
    return RetryRatio(service=budget.service, requests=requests, retries=retries, ratio=ratio)


def replay_circuit(records: Any, budget: ErrorBudget) -> tuple[CircuitTransition, ...]:
    """Replay the records of ``budget.service`` and return the circuit transitions.

    Records are ordered by timestamp; records with equal timestamps keep their
    input order.  Records for other services are ignored.  The circuit starts
    closed.  Every attempt is checked in order: an open circuit closes at the
    first attempt at or after ``opened_at + cooldown_seconds``, and a closed
    circuit opens when the window ending at that attempt breaches the budget.
    """
    _check_budget(budget)
    parsed = _parse_records(records)
    own = sorted(
        (record for record in parsed if record.service == budget.service),
        key=lambda record: record.timestamp,
    )
    transitions: list[CircuitTransition] = []
    state = CircuitState.CLOSED
    opened_at: Number = 0
    for record in own:
        now = record.timestamp
        if state is CircuitState.OPEN and now - opened_at >= budget.cooldown_seconds:
            transitions.append(CircuitTransition(budget.service, now, state, CircuitState.CLOSED))
            state = CircuitState.CLOSED
        if state is CircuitState.CLOSED:
            stats = window_retry_ratio(own, budget, now)
            if stats.requests >= budget.min_requests and stats.ratio > budget.max_retry_ratio:
                transitions.append(CircuitTransition(budget.service, now, state, CircuitState.OPEN))
                state = CircuitState.OPEN
                opened_at = now
    return tuple(transitions)


def _parse_records(records: Any) -> tuple[RetryRecord, ...]:
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple")
    return tuple(validate_record(record) for record in records)


def _check_budget(budget: Any) -> None:
    if not isinstance(budget, ErrorBudget):
        raise TypeError("budget must be an ErrorBudget")
    # Re-run validation so that a budget mutated through object.__setattr__ is caught.
    ErrorBudget.__post_init__(budget)


def _check_service(value: Any) -> None:
    if not isinstance(value, str):
        raise TypeError("service must be a string")
    if not value:
        raise ValueError("service must be a non-empty string")


def _check_bool(value: Any, name: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")


def _check_int(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")


def _check_number(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    # Integers are compared exactly; only floats need the finiteness check,
    # since math.isfinite() cannot convert very large integers.
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _check_timestamp(value: Any, name: str = "timestamp") -> None:
    _check_number(value, name)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
