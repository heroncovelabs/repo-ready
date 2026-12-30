"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each service has a :class:`RetryBudgetPolicy` that caps the share of retried
attempts (``retries / calls``) inside a sliding time window.  Call records are
replayed in timestamp order per service.  When a closed circuit has at least
``min_calls`` calls in its window and the retry ratio exceeds the service's
``retry_error_budget``, the circuit opens at that record's timestamp and sheds
calls for ``cooldown_ms``.  Once the cooldown has elapsed the circuit closes
again and its window starts empty.

The retry ratio is compared exactly with :class:`fractions.Fraction`, so the
result never depends on floating point rounding.  Output ordering is fully
determined by the input: transitions are sorted by ``(timestamp_ms, service)``
and service summaries by ``service``.

Errors: a wrong type raises :class:`TypeError`; a right type with an invalid
value raises :class:`RetryBudgetError`, a :class:`ValueError` subclass.
Standard library only.
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Sequence

__all__ = [
    "CallRecord",
    "CircuitState",
    "CircuitTransition",
    "RetryBudgetError",
    "RetryBudgetPolicy",
    "RetryBudgetReport",
    "ServiceSummary",
    "evaluate_retry_budget",
]

_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class RetryBudgetError(ValueError):
    """Raised when a record or policy holds an invalid value."""


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"


def _check_service(value: object, name: str = "service") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if _SERVICE_RE.fullmatch(value) is None:
        raise RetryBudgetError(f"{name} {value!r} is not a valid service name")
    return value


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise RetryBudgetError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_budget(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"retry_error_budget must be a float, got {type(value).__name__}"
        )
    # Compare before any float conversion so huge ints cannot overflow.
    if isinstance(value, float) and not math.isfinite(value):
        raise RetryBudgetError("retry_error_budget must be finite")
    if not 0 <= value <= 1:
        raise RetryBudgetError(
            f"retry_error_budget must be within [0, 1], got {value!r}"
        )
    return float(value) if isinstance(value, int) else value


@dataclass(frozen=True)
class CallRecord:
    """One attempted call to a service.

    ``timestamp_ms`` is a non-negative integer millisecond clock value;
    ``is_retry`` marks the attempt as a retry of an earlier failed attempt.
    """

    service: str
    timestamp_ms: int
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int(self.timestamp_ms, "timestamp_ms", 0)
        if not isinstance(self.is_retry, bool):
            raise TypeError(
                f"is_retry must be a bool, got {type(self.is_retry).__name__}"
            )


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Per-service retry budget.

    ``retry_error_budget`` is the maximum allowed retry ratio in ``[0, 1]``.
    ``window_ms`` is the sliding window length (the window covers
    ``(t - window_ms, t]``), ``min_calls`` the minimum window size before the
    budget is enforced, and ``cooldown_ms`` how long an open circuit sheds.
    """

    service: str
    retry_error_budget: float
    window_ms: int
    min_calls: int
    cooldown_ms: int

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_budget(self.retry_error_budget)
        _check_int(self.window_ms, "window_ms", 1)
        _check_int(self.min_calls, "min_calls", 1)
        _check_int(self.cooldown_ms, "cooldown_ms", 1)


@dataclass(frozen=True)
class CircuitTransition:
    service: str
    timestamp_ms: int
    from_state: CircuitState
    to_state: CircuitState
    reason: str


@dataclass(frozen=True)
class ServiceSummary:
    service: str
    final_state: CircuitState
    admitted_calls: int
    shed_calls: int


@dataclass(frozen=True)
class RetryBudgetReport:
    transitions: tuple[CircuitTransition, ...]
    services: tuple[ServiceSummary, ...]


def _simulate(
    policy: RetryBudgetPolicy, records: list[CallRecord]
) -> tuple[list[CircuitTransition], ServiceSummary]:
    budget = Fraction(policy.retry_error_budget)
    transitions: list[CircuitTransition] = []
    state = CircuitState.CLOSED
    open_until = 0
    window: deque[CallRecord] = deque()
    retries_in_window = 0
    admitted = 0
    shed = 0

    # sorted() is stable, so equal timestamps keep their input order.
    for record in sorted(records, key=lambda r: r.timestamp_ms):
        now = record.timestamp_ms
        if state is CircuitState.OPEN and now >= open_until:
            state = CircuitState.CLOSED
            transitions.append(
                CircuitTransition(
                    policy.service,
                    now,
                    CircuitState.OPEN,
                    CircuitState.CLOSED,
                    "cooldown elapsed",
                )
            )
            window.clear()
            retries_in_window = 0

        if state is CircuitState.OPEN:
            shed += 1
            continue

        admitted += 1
        window.append(record)
        if record.is_retry:
            retries_in_window += 1
        while window and window[0].timestamp_ms <= now - policy.window_ms:
            if window.popleft().is_retry:
                retries_in_window -= 1

        calls = len(window)
        if calls >= policy.min_calls and Fraction(retries_in_window, calls) > budget:
            state = CircuitState.OPEN
            open_until = now + policy.cooldown_ms
            transitions.append(
                CircuitTransition(
                    policy.service,
                    now,
                    CircuitState.CLOSED,
                    CircuitState.OPEN,
                    f"retry ratio {retries_in_window}/{calls} exceeds "
                    f"budget {policy.retry_error_budget}",
                )
            )
            window.clear()
            retries_in_window = 0

    summary = ServiceSummary(policy.service, state, admitted, shed)
    return transitions, summary


def evaluate_retry_budget(
    policies: Sequence[RetryBudgetPolicy],
    records: Sequence[CallRecord],
) -> RetryBudgetReport:
    """Replay ``records`` against ``policies`` and report circuit behaviour.

    Both arguments must be a ``list`` or ``tuple``.  Every service in
    ``records`` needs exactly one policy, and policy services must be unique.
    Empty ``records`` yield an empty report.
    """
    if not isinstance(policies, (list, tuple)):
        raise TypeError(
            f"policies must be a list or tuple, got {type(policies).__name__}"
        )
    if not isinstance(records, (list, tuple)):
        raise TypeError(
            f"records must be a list or tuple, got {type(records).__name__}"
        )

    by_service: dict[str, RetryBudgetPolicy] = {}
    for policy in policies:
        if not isinstance(policy, RetryBudgetPolicy):
            raise TypeError(
                "policies must contain RetryBudgetPolicy, "
                f"got {type(policy).__name__}"
            )
        if policy.service in by_service:
            raise RetryBudgetError(f"duplicate policy for {policy.service!r}")
        by_service[policy.service] = policy

    grouped: dict[str, list[CallRecord]] = {}
    for record in records:
        if not isinstance(record, CallRecord):
            raise TypeError(
                f"records must contain CallRecord, got {type(record).__name__}"
            )
        if record.service not in by_service:
            raise RetryBudgetError(
                f"no retry budget policy for service {record.service!r}"
            )
        grouped.setdefault(record.service, []).append(record)

    transitions: list[CircuitTransition] = []
    summaries: list[ServiceSummary] = []
    for service in sorted(by_service):
        policy = by_service[service]
        service_transitions, summary = _simulate(policy, grouped.get(service, []))
        transitions.extend(service_transitions)
        summaries.append(summary)

    transitions.sort(key=lambda t: (t.timestamp_ms, t.service))
    return RetryBudgetReport(tuple(transitions), tuple(summaries))
