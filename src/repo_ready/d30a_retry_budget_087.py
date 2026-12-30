"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library (variant d30a-087).

Each service has a :class:`RetryBudget` that caps the share of retries among
the attempts made inside a sliding time window.  :func:`evaluate_retry_budgets`
takes the budgets, a sequence of :class:`AttemptRecord` values and the
evaluation instant ``now`` (all in seconds), and returns one
:class:`BudgetStatus` per budget, sorted by service name.

Circuit rules, evaluated against the attempts inside ``(now - window, now]``:

- the circuit opens (``transition == "opened"``) when there are at least
  ``min_requests`` attempts and the retry ratio exceeds ``max_retry_ratio``;
- an open circuit closes (``transition == "closed"``) once the ratio is back
  within the budget or fewer than ``min_requests`` attempts remain;
- otherwise the state is unchanged and ``transition`` is ``None``.

Records for services without a budget are ignored.  Malformed input raises
``TypeError`` (wrong type) or ``ValueError`` (wrong value).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Optional

__all__ = [
    "AttemptRecord",
    "BudgetStatus",
    "CircuitState",
    "RetryBudget",
    "evaluate_retry_budget",
    "evaluate_retry_budgets",
]

CircuitState = Literal["closed", "open"]
Transition = Literal["opened", "closed"]

_CLOSED: CircuitState = "closed"
_OPEN: CircuitState = "open"
_STATES = (_CLOSED, _OPEN)


def _check_service(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, not {type(value).__name__}")
    return value


def _check_real(value: object, name: str) -> float:
    """Return ``value`` as a finite float; reject bools, non-numbers and inf/nan."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be a finite float") from exc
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
class AttemptRecord:
    """One request attempt.  ``is_retry`` marks re-sent attempts."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        timestamp = _check_real(self.timestamp, "timestamp")
        if timestamp < 0:
            raise ValueError("timestamp must be >= 0")
        _check_bool(self.is_retry, "is_retry")
        object.__setattr__(self, "timestamp", timestamp)


@dataclass(frozen=True)
class RetryBudget:
    """Per-service retry budget.

    ``max_retry_ratio`` is the largest allowed share of retries, in ``[0, 1]``.
    ``window_seconds`` is the sliding window length and must be positive.
    ``min_requests`` is the number of attempts needed before the circuit may open.
    """

    service: str
    window_seconds: float
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        window = _check_real(self.window_seconds, "window_seconds")
        if window <= 0:
            raise ValueError("window_seconds must be > 0")
        ratio = _check_real(self.max_retry_ratio, "max_retry_ratio")
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("max_retry_ratio must be within [0, 1]")
        _check_int(self.min_requests, "min_requests", 1)
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "max_retry_ratio", ratio)


@dataclass(frozen=True)
class BudgetStatus:
    """Evaluation of one budget over its sliding window."""

    service: str
    attempts: int
    retries: int
    retry_ratio: Optional[float]
    state: CircuitState
    transition: Optional[Transition]


def _check_budget(value: object) -> RetryBudget:
    if not isinstance(value, RetryBudget):
        raise TypeError(f"budget must be a RetryBudget, not {type(value).__name__}")
    # Re-validate: dataclass fields are mutable via object.__setattr__ only,
    # but a RetryBudget built by other means must still be sane.
    RetryBudget.__post_init__(value)
    return value


def _check_record(value: object) -> AttemptRecord:
    if not isinstance(value, AttemptRecord):
        raise TypeError(f"record must be an AttemptRecord, not {type(value).__name__}")
    AttemptRecord.__post_init__(value)
    return value


def _check_previous(value: object) -> Optional[CircuitState]:
    if value is None:
        return None
    if not isinstance(value, str) or value not in _STATES:
        raise ValueError(f"previous_state must be None, 'closed' or 'open', not {value!r}")
    return value


def _check_now(value: object) -> float:
    return _check_real(value, "now")


def _evaluate(
    budget: RetryBudget,
    records: Sequence[AttemptRecord],
    now: float,
    previous: Optional[CircuitState],
) -> BudgetStatus:
    lower = now - budget.window_seconds
    attempts = 0
    retries = 0
    for record in records:
        if record.service != budget.service:
            continue
        if record.timestamp > now:
            raise ValueError(
                f"record for {budget.service!r} at {record.timestamp} is after now={now}"
            )
        if record.timestamp <= lower:
            continue
        attempts += 1
        if record.is_retry:
            retries += 1

    ratio: Optional[float] = retries / attempts if attempts else None
    over_budget = (
        attempts >= budget.min_requests
        and Fraction(retries) > Fraction(budget.max_retry_ratio) * attempts
    )
    if over_budget:
        state: CircuitState = _OPEN
    else:
        state = _CLOSED

    transition: Optional[Transition] = None
    if state == _OPEN and previous != _OPEN:
        transition = "opened"
    elif state == _CLOSED and previous == _OPEN:
        transition = "closed"

    return BudgetStatus(
        service=budget.service,
        attempts=attempts,
        retries=retries,
        retry_ratio=ratio,
        state=state,
        transition=transition,
    )


def evaluate_retry_budget(
    budget: RetryBudget,
    records: Iterable[AttemptRecord],
    now: float,
    previous_state: Optional[CircuitState] = None,
) -> BudgetStatus:
    """Evaluate a single budget.

    ``previous_state`` is the circuit state from the last evaluation
    (``None`` means no earlier state, treated as closed for transitions).
    Records of other services are ignored; a record later than ``now`` raises
    ``ValueError``.
    """
    checked_budget = _check_budget(budget)
    checked_now = _check_now(now)
    previous = _check_previous(previous_state)
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of AttemptRecord")
    checked = tuple(_check_record(r) for r in records)
    return _evaluate(checked_budget, checked, checked_now, previous)


def evaluate_retry_budgets(
    budgets: Iterable[RetryBudget],
    records: Iterable[AttemptRecord],
    now: float,
    previous_states: Optional[Mapping[str, CircuitState]] = None,
) -> tuple[BudgetStatus, ...]:
    """Evaluate every budget against ``records`` at instant ``now``.

    Returns one :class:`BudgetStatus` per budget, sorted by service name.
    Two budgets for the same service raise ``ValueError``.  ``previous_states``
    maps service names to their last circuit state; missing services count as
    having no earlier state.  An empty ``budgets`` yields an empty tuple.
    """
    if isinstance(budgets, (str, bytes)) or not isinstance(budgets, Iterable):
        raise TypeError("budgets must be an iterable of RetryBudget")
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of AttemptRecord")
    checked_budgets = [_check_budget(b) for b in budgets]
    checked_now = _check_now(now)
    checked_records = tuple(_check_record(r) for r in records)

    previous_map: dict[str, CircuitState] = {}
    if previous_states is not None:
        if not isinstance(previous_states, Mapping):
            raise TypeError("previous_states must be a mapping or None")
        for service, state in previous_states.items():
            _check_service(service, "previous_states key")
            checked_state = _check_previous(state)
            if checked_state is None:
                raise ValueError("previous_states values must be 'closed' or 'open'")
            previous_map[service] = checked_state

    seen: set[str] = set()
    for budget in checked_budgets:
        if budget.service in seen:
            raise ValueError(f"duplicate budget for service {budget.service!r}")
        seen.add(budget.service)

    statuses = [
        _evaluate(b, checked_records, checked_now, previous_map.get(b.service))
        for b in checked_budgets
    ]
    statuses.sort(key=lambda s: s.service)
    return tuple(statuses)
