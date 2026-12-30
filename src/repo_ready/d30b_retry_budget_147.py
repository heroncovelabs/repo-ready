"""Sliding-window retry ratios against per-service error budgets (variant d30b-147).

Pure standard library.  Each service has a :class:`BudgetPolicy` that sets the
largest tolerated retry ratio (retries divided by requests) over a sliding
window of ``window_seconds``.  :class:`RetryObservation` records give the
requests and retries seen by a service at an integer timestamp.

:func:`evaluate_retry_budgets` replays the observations of each policy's
service in time order and returns one :class:`CircuitState` per policy:

- the circuit opens at a timestamp when the window holds at least
  ``min_requests`` requests and its retry ratio is above ``max_retry_ratio``;
- while open, observations are ignored;
- the circuit closes once ``cooldown_seconds`` have passed since it opened (and
  never within the second it opened), and the window then starts empty, so old
  retries cannot re-trip it.

Observations that share a timestamp are applied together, so the result does
not depend on input order.  Observations for services without a policy are
ignored.  The output is sorted by service name.  All times are integer
seconds, so the result is deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "CIRCUIT_STATES",
    "MAX_COUNT",
    "MAX_TIME",
    "BudgetPolicy",
    "CircuitState",
    "RetryObservation",
    "evaluate_retry_budgets",
]

#: Largest accepted request/retry count and timestamp (2**53, exactly representable as float).
MAX_COUNT = 2**53
MAX_TIME = 2**53

#: Circuit states, closed (traffic flows) or open (retries are over budget).
CIRCUIT_STATES = ("closed", "open")

CircuitStateName = Literal["closed", "open"]


def _check_int(value: object, field: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{field} must be between {minimum} and {maximum}, got {value}")
    return value


def _check_service(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"service must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("service must be a non-empty string")
    return value


@dataclass(frozen=True)
class RetryObservation:
    """Requests and retries seen by ``service`` at integer second ``timestamp``."""

    service: str
    timestamp: int
    requests: int
    retries: int

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_int(self.timestamp, "timestamp", 0, MAX_TIME)
        _check_int(self.requests, "requests", 0, MAX_COUNT)
        _check_int(self.retries, "retries", 0, MAX_COUNT)
        if self.retries > self.requests:
            raise ValueError(
                f"retries ({self.retries}) cannot exceed requests ({self.requests})"
            )


@dataclass(frozen=True)
class BudgetPolicy:
    """Error budget for ``service``: at most ``max_retry_ratio`` retries per request.

    ``max_retry_ratio`` is a float in ``(0, 1]``.  The window is ``window_seconds``
    long.  The circuit needs ``min_requests`` requests in the window before it can
    open, and stays open for ``cooldown_seconds``.
    """

    service: str
    max_retry_ratio: float
    window_seconds: int
    min_requests: int = 1
    cooldown_seconds: int = 0

    def __post_init__(self) -> None:
        _check_service(self.service)
        ratio = self.max_retry_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError(
                f"max_retry_ratio must be a float, got {type(ratio).__name__}"
            )
        # Check finiteness only for floats: math.isfinite() raises OverflowError on huge ints.
        if isinstance(ratio, float) and not math.isfinite(ratio):
            raise ValueError("max_retry_ratio must be finite")
        if not 0 < ratio <= 1:
            raise ValueError(f"max_retry_ratio must be in (0, 1], got {ratio}")
        _check_int(self.window_seconds, "window_seconds", 1, MAX_TIME)
        _check_int(self.min_requests, "min_requests", 1, MAX_COUNT)
        _check_int(self.cooldown_seconds, "cooldown_seconds", 0, MAX_TIME)


@dataclass(frozen=True)
class CircuitState:
    """Circuit state of one service at evaluation time ``evaluated_at``.

    ``retry_ratio`` is ``None`` when the window holds no requests.
    ``opened_at`` is set only while the circuit is open.
    """

    service: str
    state: CircuitStateName
    evaluated_at: int
    window_requests: int
    window_retries: int
    retry_ratio: float | None
    opened_at: int | None

    @property
    def is_open(self) -> bool:
        return self.state == "open"


@dataclass(frozen=True)
class _Entry:
    timestamp: int
    requests: int
    retries: int


def _window_totals(entries: list[_Entry], now: int, window_seconds: int) -> tuple[int, int]:
    requests = 0
    retries = 0
    for entry in entries:
        if now - window_seconds < entry.timestamp <= now:
            requests += entry.requests
            retries += entry.retries
    return requests, retries


def _ratio(requests: int, retries: int) -> float | None:
    return retries / requests if requests else None


def _replay(policy: BudgetPolicy, observations: list[RetryObservation], now: int) -> CircuitState:
    """Replay one service's observations (all with timestamp <= now) against its policy."""
    state: CircuitStateName = "closed"
    opened_at: int | None = None
    counted: list[_Entry] = []  # observations seen while closed since the last reset

    # Group by timestamp so that every record at one second is applied together.
    groups: dict[int, list[RetryObservation]] = {}
    for obs in observations:
        groups.setdefault(obs.timestamp, []).append(obs)

    def expire(at: int) -> None:
        nonlocal state, opened_at
        if (
            state == "open"
            and opened_at is not None
            and at > opened_at
            and at >= opened_at + policy.cooldown_seconds
        ):
            state = "closed"
            opened_at = None
            counted.clear()

    for at in sorted(groups):
        expire(at)
        if state == "open":
            continue
        requests = sum(obs.requests for obs in groups[at])
        retries = sum(obs.retries for obs in groups[at])
        counted.append(_Entry(at, requests, retries))
        window_requests, window_retries = _window_totals(counted, at, policy.window_seconds)
        ratio = _ratio(window_requests, window_retries)
        if (
            window_requests >= policy.min_requests
            and ratio is not None
            and ratio > policy.max_retry_ratio
        ):
            state = "open"
            opened_at = at

    expire(now)
    window_requests, window_retries = _window_totals(counted, now, policy.window_seconds)
    return CircuitState(
        service=policy.service,
        state=state,
        evaluated_at=now,
        window_requests=window_requests,
        window_retries=window_retries,
        retry_ratio=_ratio(window_requests, window_retries),
        opened_at=opened_at,
    )


def evaluate_retry_budgets(
    policies: list[BudgetPolicy] | tuple[BudgetPolicy, ...],
    observations: list[RetryObservation] | tuple[RetryObservation, ...],
    now: int,
) -> list[CircuitState]:
    """Return the circuit state of every policy's service at integer time ``now``.

    Raises ``TypeError`` for wrong argument or record types, and ``ValueError`` for
    duplicate policy services, observations after ``now``, or an out-of-range ``now``.
    Output is sorted by service name.
    """
    if not isinstance(policies, (list, tuple)):
        raise TypeError(f"policies must be a list or tuple, got {type(policies).__name__}")
    if not isinstance(observations, (list, tuple)):
        raise TypeError(
            f"observations must be a list or tuple, got {type(observations).__name__}"
        )
    _check_int(now, "now", 0, MAX_TIME)

    by_service: dict[str, BudgetPolicy] = {}
    for policy in policies:
        if not isinstance(policy, BudgetPolicy):
            raise TypeError(f"policies must contain BudgetPolicy, got {type(policy).__name__}")
        if policy.service in by_service:
            raise ValueError(f"duplicate policy for service {policy.service!r}")
        by_service[policy.service] = policy

    grouped: dict[str, list[RetryObservation]] = {name: [] for name in by_service}
    for obs in observations:
        if not isinstance(obs, RetryObservation):
            raise TypeError(f"observations must contain RetryObservation, got {type(obs).__name__}")
        if obs.timestamp > now:
            raise ValueError(
                f"observation for {obs.service!r} at {obs.timestamp} is after now={now}"
            )
        if obs.service in grouped:
            grouped[obs.service].append(obs)

    return [
        _replay(by_service[name], grouped[name], now)
        for name in sorted(by_service)
    ]
