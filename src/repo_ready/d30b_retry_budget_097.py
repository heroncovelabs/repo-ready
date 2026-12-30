"""Sliding-window retry budgets with deterministic circuit-open transitions.

Variant ``d30b-097``.  Each service has a :class:`RetryPolicy` that caps the
share of retried attempts inside a sliding window.  :func:`evaluate_retry_budgets`
replays attempt records for a fixed ``now_ms`` and reports, per service, the
retry ratio in the window and the circuit state after one transition step:

* ``CLOSED``   -> ``OPEN``      when the window holds at least ``min_attempts``
  attempts and the retry ratio exceeds ``max_retry_ratio``.
* ``OPEN``     -> ``HALF_OPEN``  once ``cooldown_ms`` has elapsed since opening.
* ``HALF_OPEN``-> ``OPEN``      when the budget is exceeded again, otherwise
  ``CLOSED``.

The window is ``(now_ms - window_ms, now_ms]``.  Output is sorted by service
name and does not depend on the order of the input records.  Only the standard
library is used; all inputs are validated and wrong types raise ``TypeError``,
wrong values raise ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional, Sequence, Tuple

__all__ = [
    "AttemptRecord",
    "CircuitSnapshot",
    "CircuitState",
    "RetryPolicy",
    "ServiceBudgetStatus",
    "advance_circuit",
    "evaluate_retry_budgets",
    "retry_ratio",
]


class CircuitState(str, Enum):
    """Circuit breaker state for one service."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


def _check_service(name: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _check_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _check_ratio(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float in [0, 1], got {type(value).__name__}")
    # Comparisons with ints never overflow; floats are checked for NaN/inf.
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be within [0, 1], got {value!r}")


def _check_state(value: object) -> None:
    if not isinstance(value, CircuitState):
        raise TypeError(f"state must be a CircuitState, got {type(value).__name__}")


@dataclass(frozen=True)
class RetryPolicy:
    """Retry budget for one service.

    ``max_retry_ratio`` is the allowed fraction of retried attempts in the
    window, ``window_ms`` the window length, ``min_attempts`` the minimum number
    of attempts before the budget is enforced, and ``cooldown_ms`` how long an
    open circuit waits before it allows a half-open probe.
    """

    service: str
    max_retry_ratio: float
    window_ms: int
    min_attempts: int = 1
    cooldown_ms: int = 0

    def __post_init__(self) -> None:
        _check_service("service", self.service)
        _check_ratio("max_retry_ratio", self.max_retry_ratio)
        _check_int("window_ms", self.window_ms, 1)
        _check_int("min_attempts", self.min_attempts, 1)
        _check_int("cooldown_ms", self.cooldown_ms, 0)


@dataclass(frozen=True)
class AttemptRecord:
    """One request attempt observed for ``service`` at ``timestamp_ms``."""

    service: str
    timestamp_ms: int
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service("service", self.service)
        _check_int("timestamp_ms", self.timestamp_ms, 0)
        if not isinstance(self.is_retry, bool):
            raise TypeError(
                f"is_retry must be a bool, got {type(self.is_retry).__name__}"
            )


@dataclass(frozen=True)
class CircuitSnapshot:
    """Circuit state carried between evaluations.

    ``opened_at_ms`` is set exactly when ``state`` is ``OPEN``.
    """

    state: CircuitState = CircuitState.CLOSED
    opened_at_ms: Optional[int] = None

    def __post_init__(self) -> None:
        _check_state(self.state)
        if self.state is CircuitState.OPEN:
            if self.opened_at_ms is None:
                raise ValueError("OPEN snapshot requires opened_at_ms")
            _check_int("opened_at_ms", self.opened_at_ms, 0)
        elif self.opened_at_ms is not None:
            raise ValueError("opened_at_ms is only allowed when state is OPEN")


@dataclass(frozen=True)
class ServiceBudgetStatus:
    """Evaluation result for one service."""

    service: str
    attempts: int
    retries: int
    retry_ratio: float
    budget_exceeded: bool
    circuit: CircuitSnapshot


def retry_ratio(retries: int, attempts: int) -> float:
    """Return ``retries / attempts``, or ``0.0`` when there are no attempts."""
    _check_int("retries", retries, 0)
    _check_int("attempts", attempts, 0)
    if retries > attempts:
        raise ValueError("retries cannot exceed attempts")
    if attempts == 0:
        return 0.0
    return retries / attempts


def advance_circuit(
    previous: CircuitSnapshot,
    policy: RetryPolicy,
    budget_exceeded: bool,
    now_ms: int,
) -> CircuitSnapshot:
    """Apply one deterministic circuit transition at ``now_ms``."""
    if not isinstance(previous, CircuitSnapshot):
        raise TypeError(
            f"previous must be a CircuitSnapshot, got {type(previous).__name__}"
        )
    if not isinstance(policy, RetryPolicy):
        raise TypeError(f"policy must be a RetryPolicy, got {type(policy).__name__}")
    if not isinstance(budget_exceeded, bool):
        raise TypeError(
            f"budget_exceeded must be a bool, got {type(budget_exceeded).__name__}"
        )
    _check_int("now_ms", now_ms, 0)

    if previous.state is CircuitState.CLOSED:
        if budget_exceeded:
            return CircuitSnapshot(CircuitState.OPEN, now_ms)
        return previous
    if previous.state is CircuitState.OPEN:
        assert previous.opened_at_ms is not None
        if now_ms - previous.opened_at_ms >= policy.cooldown_ms:
            return CircuitSnapshot(CircuitState.HALF_OPEN, None)
        return previous
    # HALF_OPEN: a probe either stays within budget (close) or re-opens.
    if budget_exceeded:
        return CircuitSnapshot(CircuitState.OPEN, now_ms)
    return CircuitSnapshot(CircuitState.CLOSED, None)


def evaluate_retry_budgets(
    records: Sequence[AttemptRecord],
    policies: Sequence[RetryPolicy],
    now_ms: int,
    previous: Optional[Mapping[str, CircuitSnapshot]] = None,
) -> Tuple[ServiceBudgetStatus, ...]:
    """Evaluate every policy's sliding window at ``now_ms``.

    Records outside ``(now_ms - window_ms, now_ms]`` are ignored, but every
    record must still be well formed, must name a service with a policy, and
    must not lie in the future.  ``previous`` maps service names to the circuit
    snapshots from an earlier evaluation; services absent from it start CLOSED.
    Returns one status per policy, sorted by service name.
    """
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"records must be a list or tuple, got {type(records).__name__}")
    if not isinstance(policies, (list, tuple)):
        raise TypeError(f"policies must be a list or tuple, got {type(policies).__name__}")
    _check_int("now_ms", now_ms, 0)

    by_service: dict[str, RetryPolicy] = {}
    for policy in policies:
        if not isinstance(policy, RetryPolicy):
            raise TypeError(
                f"policies must contain RetryPolicy, got {type(policy).__name__}"
            )
        if policy.service in by_service:
            raise ValueError(f"duplicate policy for service {policy.service!r}")
        by_service[policy.service] = policy

    if previous is not None:
        if not isinstance(previous, Mapping):
            raise TypeError(f"previous must be a mapping, got {type(previous).__name__}")
        for service, snapshot in previous.items():
            _check_service("previous key", service)
            if service not in by_service:
                raise ValueError(f"previous state for unknown service {service!r}")
            if not isinstance(snapshot, CircuitSnapshot):
                raise TypeError(
                    "previous values must be CircuitSnapshot, "
                    f"got {type(snapshot).__name__}"
                )

    counts: dict[str, list[int]] = {service: [0, 0] for service in by_service}
    for record in records:
        if not isinstance(record, AttemptRecord):
            raise TypeError(
                f"records must contain AttemptRecord, got {type(record).__name__}"
            )
        if record.service not in by_service:
            raise ValueError(f"record for unknown service {record.service!r}")
        if record.timestamp_ms > now_ms:
            raise ValueError(
                f"record timestamp {record.timestamp_ms} is after now_ms {now_ms}"
            )
        policy = by_service[record.service]
        if record.timestamp_ms <= now_ms - policy.window_ms:
            continue
        counts[record.service][0] += 1
        if record.is_retry:
            counts[record.service][1] += 1

    results = []
    for service in sorted(by_service):
        policy = by_service[service]
        attempts, retries = counts[service]
        ratio = retry_ratio(retries, attempts)
        exceeded = attempts >= policy.min_attempts and ratio > policy.max_retry_ratio
        prior = CircuitSnapshot() if previous is None else previous.get(service, CircuitSnapshot())
        circuit = advance_circuit(prior, policy, exceeded, now_ms)
        results.append(
            ServiceBudgetStatus(
                service=service,
                attempts=attempts,
                retries=retries,
                retry_ratio=ratio,
                budget_exceeded=exceeded,
                circuit=circuit,
            )
        )
    return tuple(results)
