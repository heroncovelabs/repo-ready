"""Sliding-window retry budgets with deterministic circuit-open transitions.

Pure standard library.  Each attempt a service makes is reported as a
:class:`RetryRecord` with an integer millisecond timestamp, whether the
attempt was a retry, and whether it failed.  A :class:`ServicePolicy` gives
the window length, the maximum allowed retry ratio and the error budget (the
maximum allowed failed-attempt ratio).

:func:`evaluate_service` counts the attempts whose timestamp lies in the
half-open window ``(now_ms - window_ms, now_ms]`` and reports the circuit
state:

- ``open`` when the retry ratio exceeds ``max_retry_ratio`` or the error
  ratio exceeds ``error_budget``;
- ``closed`` otherwise.  A circuit that was ``open`` closes again once the
  window is back within both limits.

Ratios are compared exactly (as :class:`fractions.Fraction`), so a ratio equal
to a limit is within budget.  A window with no attempts has ratios of ``0.0``
and a closed circuit.  :func:`evaluate_services` applies this to several
policies and returns the statuses sorted by service name.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "CLOSED",
    "OPEN",
    "STATES",
    "RetryRecord",
    "ServicePolicy",
    "ServiceStatus",
    "evaluate_service",
    "evaluate_services",
]

CLOSED = "closed"
OPEN = "open"
STATES = (CLOSED, OPEN)


def _check_service(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _check_timestamp(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")
    return value


def _check_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a bool, got {type(value).__name__}")
    return value


def _check_ratio(value: object, field_name: str) -> float:
    """Validate a ratio in [0, 1] without converting huge integers to float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number, got {type(value).__name__}")
    if isinstance(value, int):
        if value not in (0, 1):
            raise ValueError(f"{field_name} must be between 0 and 1, got {value}")
        return float(value)
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value}")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{field_name} must be between 0 and 1, got {value}")
    return float(value)


def _check_state(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a str, got {type(value).__name__}")
    if value not in STATES:
        raise ValueError(f"{field_name} must be one of {STATES}, got {value!r}")
    return value


@dataclass(frozen=True)
class RetryRecord:
    """One attempt made by a service.

    ``timestamp_ms`` is a non-negative integer; ``is_retry`` marks a retry of
    an earlier attempt; ``is_error`` marks an attempt that failed.
    """

    service: str
    timestamp_ms: int
    is_retry: bool
    is_error: bool

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        _check_timestamp(self.timestamp_ms, "timestamp_ms")
        _check_bool(self.is_retry, "is_retry")
        _check_bool(self.is_error, "is_error")


@dataclass(frozen=True)
class ServicePolicy:
    """Retry and error budget for one service over a sliding window.

    ``window_ms`` must be a positive int.  ``max_retry_ratio`` and
    ``error_budget`` are numbers in ``[0, 1]``.
    """

    service: str
    window_ms: int
    max_retry_ratio: float
    error_budget: float

    def __post_init__(self) -> None:
        _check_service(self.service, "service")
        if isinstance(self.window_ms, bool) or not isinstance(self.window_ms, int):
            raise TypeError(
                f"window_ms must be an int, got {type(self.window_ms).__name__}"
            )
        if self.window_ms <= 0:
            raise ValueError(f"window_ms must be > 0, got {self.window_ms}")
        object.__setattr__(
            self, "max_retry_ratio", _check_ratio(self.max_retry_ratio, "max_retry_ratio")
        )
        object.__setattr__(self, "error_budget", _check_ratio(self.error_budget, "error_budget"))


@dataclass(frozen=True)
class ServiceStatus:
    """Result of evaluating one policy at one instant."""

    service: str
    state: str
    previous_state: str
    transitioned: bool
    attempts: int
    retries: int
    errors: int
    retry_ratio: float
    error_ratio: float
    reasons: tuple[str, ...] = field(default=())


def _validate_record(record: object) -> RetryRecord:
    if not isinstance(record, RetryRecord):
        raise TypeError(f"records must be RetryRecord, got {type(record).__name__}")
    # Re-run validation so records built by bypassing __init__ are still checked.
    RetryRecord.__post_init__(record)
    return record


def _validate_now(now_ms: object) -> int:
    return _check_timestamp(now_ms, "now_ms")


def _exceeds(count: int, attempts: int, limit: float) -> bool:
    if attempts == 0:
        return False
    return Fraction(count, attempts) > Fraction(limit)


def _evaluate(
    policy: ServicePolicy,
    records: tuple[RetryRecord, ...],
    now_ms: int,
    previous_state: str,
) -> ServiceStatus:
    window_start = now_ms - policy.window_ms
    attempts = retries = errors = 0
    for record in records:
        if record.service != policy.service:
            continue
        if record.timestamp_ms > now_ms:
            raise ValueError(
                f"record for {policy.service!r} at {record.timestamp_ms} is after now_ms {now_ms}"
            )
        if record.timestamp_ms <= window_start:
            continue
        attempts += 1
        retries += int(record.is_retry)
        errors += int(record.is_error)

    reasons: list[str] = []
    if _exceeds(retries, attempts, policy.max_retry_ratio):
        reasons.append("retry_ratio_exceeded")
    if _exceeds(errors, attempts, policy.error_budget):
        reasons.append("error_budget_exceeded")

    state = OPEN if reasons else CLOSED
    return ServiceStatus(
        service=policy.service,
        state=state,
        previous_state=previous_state,
        transitioned=state != previous_state,
        attempts=attempts,
        retries=retries,
        errors=errors,
        retry_ratio=retries / attempts if attempts else 0.0,
        error_ratio=errors / attempts if attempts else 0.0,
        reasons=tuple(reasons),
    )


def evaluate_service(
    policy: object,
    records: Iterable[RetryRecord],
    now_ms: int,
    previous_state: str = CLOSED,
) -> ServiceStatus:
    """Evaluate one :class:`ServicePolicy` over the records at ``now_ms``.

    Records for other services are validated and then ignored.  A record for
    this service stamped after ``now_ms`` raises :class:`ValueError`.
    """
    if not isinstance(policy, ServicePolicy):
        raise TypeError(f"policy must be ServicePolicy, got {type(policy).__name__}")
    validated = tuple(_validate_record(r) for r in _as_iterable(records, "records"))
    now = _validate_now(now_ms)
    previous = _check_state(previous_state, "previous_state")
    return _evaluate(policy, validated, now, previous)


def _as_iterable(value: object, field_name: str) -> Iterable[object]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"{field_name} must be an iterable of records")
    return value


def evaluate_services(
    policies: Iterable[ServicePolicy],
    records: Iterable[RetryRecord],
    now_ms: int,
    previous_states: Mapping[str, str] | None = None,
) -> tuple[ServiceStatus, ...]:
    """Evaluate several policies, returning statuses sorted by service name.

    ``previous_states`` maps service names to their prior circuit state;
    services not listed start ``closed``.  Duplicate policy services raise
    :class:`ValueError`.  ``None`` means no previous states are given.
    """
    policy_list = list(_as_iterable(policies, "policies"))
    for policy in policy_list:
        if not isinstance(policy, ServicePolicy):
            raise TypeError(f"policies must be ServicePolicy, got {type(policy).__name__}")
    names = [p.service for p in policy_list]
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"duplicate policy services: {dupes}")

    validated = tuple(_validate_record(r) for r in _as_iterable(records, "records"))
    now = _validate_now(now_ms)

    if previous_states is None:
        previous_map: Mapping[str, str] = {}
    elif isinstance(previous_states, Mapping):
        previous_map = previous_states
    else:
        raise TypeError("previous_states must be a mapping or None")
    checked_previous: dict[str, str] = {}
    for key, value in previous_map.items():
        _check_service(key, "previous_states key")
        checked_previous[key] = _check_state(value, f"previous_states[{key!r}]")

    statuses = [
        _evaluate(p, validated, now, checked_previous.get(p.service, CLOSED))
        for p in policy_list
    ]
    return tuple(sorted(statuses, key=lambda s: s.service))
