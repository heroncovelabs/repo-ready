"""Sliding-window retry budget tracking with deterministic circuit transitions.

Pure standard library (variant d29a-087).

A service gets a :class:`RetryBudgetPolicy` that sets the share of attempts
allowed to be retries (its error budget, as a ratio in ``[0, 1]``), the width
of the sliding window in seconds, and the minimum number of attempts in the
window before the budget is enforced.

Observations are :class:`RetrySample` records: one per time bucket, giving the
``attempts`` made and how many of them were ``retries``.

:func:`evaluate_retry_budgets` keeps only the samples whose timestamp lies in
the half-open window ``(now - window_seconds, now]`` for each policy, computes
the retry ratio ``retries / attempts`` and derives the circuit state:

- ``open`` when the window holds at least ``min_attempts`` attempts and the
  retry ratio is strictly greater than ``budget_ratio``;
- ``closed`` otherwise.

Given the previous circuit states, each status also reports whether the
circuit ``opened``, ``closed`` or did not transition (``None``).

Results are sorted by service name, so the output is deterministic.  Invalid
inputs raise :class:`RetryBudgetError`, a ``ValueError`` subclass.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, Optional

__all__ = [
    "CircuitState",
    "RetryBudgetError",
    "RetryBudgetPolicy",
    "RetrySample",
    "ServiceRetryStatus",
    "evaluate_retry_budgets",
]

CircuitState = Literal["closed", "open"]
Transition = Optional[Literal["opened", "closed"]]

_CLOSED: CircuitState = "closed"
_OPEN: CircuitState = "open"
_CIRCUIT_STATES = (_CLOSED, _OPEN)


class RetryBudgetError(ValueError):
    """Raised when a policy, sample or argument is malformed."""


def _require_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetryBudgetError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise RetryBudgetError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_service(value: object, name: str = "service") -> str:
    if not isinstance(value, str):
        raise RetryBudgetError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise RetryBudgetError(f"{name} must be a non-empty string")
    return value


def _require_ratio(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetryBudgetError(f"{name} must be a float in [0, 1], got {type(value).__name__}")
    if isinstance(value, int):
        # Check the range on the int itself so a huge int never reaches float().
        if value not in (0, 1):
            raise RetryBudgetError(f"{name} must be in [0, 1], got {value}")
        return float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise RetryBudgetError(f"{name} must be a finite float in [0, 1], got {value}")
    return float(value)


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Error budget for one service.

    ``budget_ratio`` is the maximum allowed share of retries among attempts in
    the window. ``window_seconds`` (>= 1) is the sliding window width.
    ``min_attempts`` (>= 1) is how many attempts the window must hold before
    the budget is enforced.
    """

    service: str
    budget_ratio: float
    window_seconds: int
    min_attempts: int = 1

    def __post_init__(self) -> None:
        _require_service(self.service)
        object.__setattr__(self, "budget_ratio", _require_ratio(self.budget_ratio, "budget_ratio"))
        _require_int(self.window_seconds, "window_seconds", 1)
        _require_int(self.min_attempts, "min_attempts", 1)


@dataclass(frozen=True)
class RetrySample:
    """Attempts and retries observed for one service at one timestamp (seconds)."""

    service: str
    timestamp: int
    attempts: int
    retries: int

    def __post_init__(self) -> None:
        _require_service(self.service)
        _require_int(self.timestamp, "timestamp", 0)
        _require_int(self.attempts, "attempts", 0)
        _require_int(self.retries, "retries", 0)
        if self.retries > self.attempts:
            raise RetryBudgetError(
                f"retries ({self.retries}) cannot exceed attempts ({self.attempts})"
            )


@dataclass(frozen=True)
class ServiceRetryStatus:
    """Budget evaluation of one service over its sliding window."""

    service: str
    budget_ratio: float
    window_seconds: int
    window_attempts: int
    window_retries: int
    retry_ratio: Optional[float]
    state: CircuitState
    transition: Transition


def _state_for(policy: RetryBudgetPolicy, attempts: int, retries: int) -> CircuitState:
    if attempts < policy.min_attempts:
        return _CLOSED
    if retries / attempts > policy.budget_ratio:
        return _OPEN
    return _CLOSED


def _validate_previous(
    previous_states: Optional[Mapping[str, CircuitState]],
) -> dict[str, CircuitState]:
    if previous_states is None:
        return {}
    if not isinstance(previous_states, Mapping):
        raise RetryBudgetError(
            f"previous_states must be a mapping, got {type(previous_states).__name__}"
        )
    checked: dict[str, CircuitState] = {}
    for service, state in previous_states.items():
        _require_service(service, "previous_states key")
        if not isinstance(state, str) or state not in _CIRCUIT_STATES:
            raise RetryBudgetError(
                f"previous state for {service!r} must be 'closed' or 'open', got {state!r}"
            )
        checked[service] = state
    return checked


def evaluate_retry_budgets(
    policies: Iterable[RetryBudgetPolicy],
    samples: Iterable[RetrySample],
    now: int,
    previous_states: Optional[Mapping[str, CircuitState]] = None,
) -> list[ServiceRetryStatus]:
    """Evaluate every policy's sliding-window retry ratio and circuit state.

    ``now`` is the evaluation time in seconds.  A sample counts when
    ``now - window_seconds < timestamp <= now``.  Samples timestamped after
    ``now`` are rejected, as are samples for services without a policy and
    duplicate policies for one service.  ``previous_states`` maps service
    names to their last known circuit state; when given, each status reports
    the transition from it (services absent from it report ``None``).

    Returns one :class:`ServiceRetryStatus` per policy, sorted by service name.
    """
    if not isinstance(policies, Iterable) or isinstance(policies, (str, bytes)):
        raise RetryBudgetError("policies must be an iterable of RetryBudgetPolicy")
    if not isinstance(samples, Iterable) or isinstance(samples, (str, bytes)):
        raise RetryBudgetError("samples must be an iterable of RetrySample")
    _require_int(now, "now", 0)
    previous = _validate_previous(previous_states)

    by_service: dict[str, RetryBudgetPolicy] = {}
    for policy in policies:
        if not isinstance(policy, RetryBudgetPolicy):
            raise RetryBudgetError(
                f"policies must contain RetryBudgetPolicy, got {type(policy).__name__}"
            )
        if policy.service in by_service:
            raise RetryBudgetError(f"duplicate policy for service {policy.service!r}")
        by_service[policy.service] = policy

    totals: dict[str, list[int]] = {service: [0, 0] for service in by_service}
    for sample in samples:
        if not isinstance(sample, RetrySample):
            raise RetryBudgetError(
                f"samples must contain RetrySample, got {type(sample).__name__}"
            )
        if sample.service not in by_service:
            raise RetryBudgetError(f"sample for unknown service {sample.service!r}")
        if sample.timestamp > now:
            raise RetryBudgetError(
                f"sample timestamp {sample.timestamp} is after now={now}"
            )
        policy = by_service[sample.service]
        if sample.timestamp <= now - policy.window_seconds:
            continue
        totals[sample.service][0] += sample.attempts
        totals[sample.service][1] += sample.retries

    results: list[ServiceRetryStatus] = []
    for service in sorted(by_service):
        policy = by_service[service]
        attempts, retries = totals[service]
        state = _state_for(policy, attempts, retries)
        ratio = retries / attempts if attempts else None
        before = previous.get(service)
        transition: Transition = None
        if before is not None and before != state:
            transition = "opened" if state == _OPEN else "closed"
        results.append(
            ServiceRetryStatus(
                service=service,
                budget_ratio=policy.budget_ratio,
                window_seconds=policy.window_seconds,
                window_attempts=attempts,
                window_retries=retries,
                retry_ratio=ratio,
                state=state,
                transition=transition,
            )
        )
    return results
