"""Sliding-window retry budgets per service with deterministic circuit-open state.

A :class:`RetryObservation` records one request for a service at a timestamp
(in seconds, on any monotonic clock chosen by the caller) and whether that
request was a retry.  :func:`evaluate_budget` counts the observations inside
the half-open window ``(now - window_seconds, now]`` and compares the retry
ratio ``retries / requests`` with the policy's ``max_retry_ratio``.

The circuit for a service is *open* when the window holds at least
``min_requests`` requests and the retry ratio is strictly greater than the
budget.  A ratio equal to the budget keeps the circuit closed.  An empty
window has a ratio of ``0.0`` and a closed circuit.  The result depends only
on the inputs, so repeated evaluation is deterministic.

Observations are never mutated.  :func:`evaluate_budgets` returns one status
per policy, sorted by service name.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BudgetStatus",
    "RetryBudgetPolicy",
    "RetryObservation",
    "evaluate_budget",
    "evaluate_budgets",
    "sliding_window",
]


@dataclass(frozen=True)
class RetryObservation:
    """One request for ``service`` at ``timestamp`` that may be a retry."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _require_service(self.service)
        _require_time("timestamp", self.timestamp)
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Error budget for one service.

    ``window_seconds`` must be positive, ``max_retry_ratio`` must lie in
    ``[0, 1]`` and ``min_requests`` must be at least 1.
    """

    service: str
    window_seconds: float
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _require_service(self.service)
        _require_number("window_seconds", self.window_seconds)
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        _require_number("max_retry_ratio", self.max_retry_ratio)
        if not 0 <= self.max_retry_ratio <= 1:
            raise ValueError("max_retry_ratio must be within [0, 1]")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an int")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")


@dataclass(frozen=True)
class BudgetStatus:
    """Evaluation of one service's retry budget at time ``now``."""

    service: str
    now: float
    window_seconds: float
    requests: int
    retries: int
    retry_ratio: float
    circuit_open: bool


def sliding_window(
    observations: Iterable[RetryObservation],
    now: float,
    window_seconds: float,
) -> tuple[RetryObservation, ...]:
    """Return observations inside ``(now - window_seconds, now]``.

    The result is sorted by ``(timestamp, service, is_retry)``.  Any
    observation later than ``now`` is rejected with ``ValueError``.
    """
    _require_time("now", now)
    _require_number("window_seconds", window_seconds)
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    items = _as_observations(observations)
    for item in items:
        if item.timestamp > now:
            raise ValueError("observation timestamp is later than now")
    start = now - window_seconds
    selected = [item for item in items if start < item.timestamp <= now]
    return tuple(sorted(selected, key=_sort_key))


def evaluate_budget(
    policy: RetryBudgetPolicy,
    observations: Iterable[RetryObservation],
    now: float,
) -> BudgetStatus:
    """Evaluate ``policy`` against the observations for its service."""
    if not isinstance(policy, RetryBudgetPolicy):
        raise TypeError("policy must be a RetryBudgetPolicy")
    items = _as_observations(observations)
    own = [item for item in items if item.service == policy.service]
    window = sliding_window(own, now, policy.window_seconds)
    requests = len(window)
    retries = sum(1 for item in window if item.is_retry)
    ratio = retries / requests if requests else 0.0
    circuit_open = requests >= policy.min_requests and ratio > policy.max_retry_ratio
    return BudgetStatus(
        service=policy.service,
        now=float(now),
        window_seconds=float(policy.window_seconds),
        requests=requests,
        retries=retries,
        retry_ratio=ratio,
        circuit_open=circuit_open,
    )


def evaluate_budgets(
    policies: Iterable[RetryBudgetPolicy],
    observations: Iterable[RetryObservation],
    now: float,
) -> tuple[BudgetStatus, ...]:
    """Evaluate every policy, returning statuses sorted by service name.

    Observations for services without a policy are ignored.  Two policies
    for the same service raise ``ValueError``.
    """
    policy_list = list(policies)
    for policy in policy_list:
        if not isinstance(policy, RetryBudgetPolicy):
            raise TypeError("policies must contain only RetryBudgetPolicy items")
    names = [policy.service for policy in policy_list]
    if len(set(names)) != len(names):
        raise ValueError("duplicate policy service")
    items = _as_observations(observations)
    statuses = [evaluate_budget(policy, items, now) for policy in policy_list]
    return tuple(sorted(statuses, key=lambda status: status.service))


def _as_observations(observations: Iterable[RetryObservation]) -> tuple[RetryObservation, ...]:
    items = tuple(observations)
    for item in items:
        if not isinstance(item, RetryObservation):
            raise TypeError("observations must contain only RetryObservation items")
    return items


def _sort_key(item: RetryObservation) -> tuple[float, str, bool]:
    return (item.timestamp, item.service, item.is_retry)


def _require_service(value: object) -> None:
    if not isinstance(value, str):
        raise TypeError("service must be a str")
    if not value.strip():
        raise ValueError("service must be non-empty")


def _require_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _require_time(name: str, value: object) -> None:
    _require_number(name, value)
    if value < 0:  # type: ignore[operator]
        raise ValueError(f"{name} must be non-negative")
