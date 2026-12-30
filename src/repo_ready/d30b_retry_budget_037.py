"""Sliding-window retry budgets with deterministic circuit-open transitions.

Variant d30b-037.

Each service has a retry budget: the share of attempted calls inside a sliding
window that may be retries.  :func:`evaluate_retry_budgets` replays a batch of
:class:`RetryRecord` values per service in a canonical order
``(service, timestamp, is_retry)``, so the outcome never depends on the order
of the input sequence.

Circuit behaviour, per service:

* ``CLOSED``: every record is counted in the window.  Once the window holds at
  least ``min_samples`` attempts and its retry ratio (``retries / attempts``,
  compared exactly as a :class:`fractions.Fraction`) is strictly greater than
  ``max_retry_ratio``, the circuit opens at that record's timestamp.
* ``OPEN``: records are shed (counted in ``shed_count``, never in the window)
  until ``cooldown_seconds`` have elapsed since the circuit opened.  The first
  record at or after that point closes the circuit again, clears the window and
  is then processed as a ``CLOSED`` record.

Only the standard library is used.  Invalid arguments raise :class:`TypeError`
when the type is wrong and :class:`ValueError` when the value is out of range.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

__all__ = [
    "CircuitState",
    "CircuitTransition",
    "RetryBudgetPolicy",
    "RetryRecord",
    "ServiceBudgetStatus",
    "evaluate_retry_budgets",
]


class CircuitState(Enum):
    """Circuit state of one service after replaying its records."""

    CLOSED = "closed"
    OPEN = "open"


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Budget parameters shared by every service.

    ``max_retry_ratio`` is a finite number in ``[0, 1]``; ``window_seconds``
    is a positive integer; ``min_samples`` is a positive integer;
    ``cooldown_seconds`` is a non-negative integer.  Values are validated on
    construction.
    """

    max_retry_ratio: float
    window_seconds: int
    min_samples: int = 1
    cooldown_seconds: int = 0

    def __post_init__(self) -> None:
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError("max_retry_ratio must be a number")
        if isinstance(ratio, float):
            if not math.isfinite(ratio):
                raise ValueError("max_retry_ratio must be finite")
        if not 0 <= ratio <= 1:
            raise ValueError("max_retry_ratio must be within [0, 1]")
        _require_int(self.window_seconds, "window_seconds")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        _require_int(self.min_samples, "min_samples")
        if self.min_samples <= 0:
            raise ValueError("min_samples must be positive")
        _require_int(self.cooldown_seconds, "cooldown_seconds")
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must not be negative")


@dataclass(frozen=True)
class RetryRecord:
    """One attempted call to ``service`` at ``timestamp`` (whole seconds).

    ``is_retry`` is ``True`` when the attempt is a retry of an earlier call.
    """

    service: str
    timestamp: int
    is_retry: bool

    def __post_init__(self) -> None:
        if not isinstance(self.service, str):
            raise TypeError("service must be a string")
        if self.service.strip() == "":
            raise ValueError("service must not be empty")
        _require_int(self.timestamp, "timestamp")
        if self.timestamp < 0:
            raise ValueError("timestamp must not be negative")
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit state change at ``timestamp``."""

    timestamp: int
    state: CircuitState


@dataclass(frozen=True)
class ServiceBudgetStatus:
    """Replay result for one service.

    ``attempts_in_window`` and ``retries_in_window`` describe the sliding window
    at the service's last record; ``retry_ratio`` is ``0.0`` when the window is
    empty.  ``transitions`` lists every state change in order and
    ``shed_count`` counts records dropped while the circuit was open.
    """

    service: str
    state: CircuitState
    attempts_in_window: int
    retries_in_window: int
    retry_ratio: float
    transitions: tuple[CircuitTransition, ...]
    shed_count: int


def _require_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")


def _validate_policy(policy: object) -> RetryBudgetPolicy:
    if not isinstance(policy, RetryBudgetPolicy):
        raise TypeError("policy must be a RetryBudgetPolicy")
    return policy


def _validate_records(records: object) -> tuple[RetryRecord, ...]:
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple")
    for item in records:
        if not isinstance(item, RetryRecord):
            raise TypeError("every record must be a RetryRecord")
    return tuple(records)


def _replay_service(
    service: str,
    records: Sequence[RetryRecord],
    policy: RetryBudgetPolicy,
) -> ServiceBudgetStatus:
    state = CircuitState.CLOSED
    opened_at = 0
    window: list[RetryRecord] = []
    transitions: list[CircuitTransition] = []
    shed = 0
    last_ts = records[-1].timestamp

    for record in records:
        now = record.timestamp
        if state is CircuitState.OPEN:
            if now - opened_at < policy.cooldown_seconds:
                shed += 1
                continue
            state = CircuitState.CLOSED
            window.clear()
            transitions.append(CircuitTransition(now, state))

        window = [r for r in window if r.timestamp > now - policy.window_seconds]
        window.append(record)
        attempts = len(window)
        retries = sum(1 for r in window if r.is_retry)
        if attempts >= policy.min_samples and Fraction(retries, attempts) > Fraction(
            policy.max_retry_ratio
        ):
            state = CircuitState.OPEN
            opened_at = now
            transitions.append(CircuitTransition(now, state))

    window = [r for r in window if r.timestamp > last_ts - policy.window_seconds]
    attempts = len(window)
    retries = sum(1 for r in window if r.is_retry)
    ratio = retries / attempts if attempts else 0.0
    return ServiceBudgetStatus(
        service=service,
        state=state,
        attempts_in_window=attempts,
        retries_in_window=retries,
        retry_ratio=ratio,
        transitions=tuple(transitions),
        shed_count=shed,
    )


def evaluate_retry_budgets(
    records: Sequence[RetryRecord],
    policy: RetryBudgetPolicy,
) -> tuple[ServiceBudgetStatus, ...]:
    """Replay ``records`` per service and return one status per service.

    Statuses are sorted by service name.  An empty ``records`` yields ``()``.
    The result does not depend on the order of ``records``.
    """
    items = _validate_records(records)
    _validate_policy(policy)

    by_service: dict[str, list[RetryRecord]] = {}
    for record in items:
        by_service.setdefault(record.service, []).append(record)

    statuses = []
    for service in sorted(by_service):
        ordered = sorted(
            by_service[service],
            key=lambda r: (r.timestamp, r.is_retry),
        )
        statuses.append(_replay_service(service, ordered, policy))
    return tuple(statuses)
