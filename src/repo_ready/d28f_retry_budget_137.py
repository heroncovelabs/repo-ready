"""Sliding-window retry budget tracking with deterministic circuit transitions.

Each service has an error budget expressed as the maximum fraction of
attempts in a sliding time window that may be retries.  :func:`evaluate_retry_budgets`
consumes :class:`RetryEvent` records and, for every service, reports the retry
ratio observed in the window ``(now - window_seconds, now]``.

Circuit behaviour is a pure function of the inputs:

* ``closed``  – fewer than ``min_requests`` attempts in the window, or the
  retry ratio is at or below ``max_retry_ratio``.
* ``open``    – enough attempts and the retry ratio exceeds the budget.

An open circuit reports ``reopen_at`` = the time of the most recent opening
event plus ``cooldown_seconds``; it is marked ``half_open`` once ``now`` has
reached that time, so callers can probe the service again.

All outputs are sorted by service name so results are deterministic.  Inputs
are validated strictly and malformed values raise ``TypeError``/``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

CIRCUIT_CLOSED = "closed"
CIRCUIT_OPEN = "open"
CIRCUIT_HALF_OPEN = "half_open"


@dataclass(frozen=True)
class RetryEvent:
    """A single service attempt observed at ``timestamp`` seconds."""

    service: str
    timestamp: float
    is_retry: bool


@dataclass(frozen=True)
class RetryBudgetConfig:
    """Budget parameters shared by all services in one evaluation.

    ``window_seconds`` must be positive, ``max_retry_ratio`` lies in
    ``[0, 1]``, ``min_requests`` and ``cooldown_seconds`` are non-negative
    (``cooldown_seconds`` is a number, ``min_requests`` an int).
    """

    window_seconds: float
    max_retry_ratio: float
    min_requests: int = 1
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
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
        _require_number("cooldown_seconds", self.cooldown_seconds)
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be non-negative")


@dataclass(frozen=True)
class ServiceBudgetStatus:
    """Budget evaluation result for one service."""

    service: str
    window_requests: int
    window_retries: int
    retry_ratio: float
    circuit_state: str
    reopen_at: float | None


def _require_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")


def _validate_event(event: object) -> RetryEvent:
    if not isinstance(event, RetryEvent):
        raise TypeError("events must be RetryEvent instances")
    if not isinstance(event.service, str) or not event.service.strip():
        raise ValueError("event service must be a non-empty string")
    _require_number("timestamp", event.timestamp)
    if not isinstance(event.is_retry, bool):
        raise TypeError("is_retry must be a bool")
    return event


def evaluate_retry_budgets(
    events: Iterable[RetryEvent],
    config: RetryBudgetConfig,
    now: float,
) -> tuple[ServiceBudgetStatus, ...]:
    """Evaluate every service's retry budget at time ``now``.

    Only events with ``now - window_seconds < timestamp <= now`` count toward
    the window; events after ``now`` are rejected as malformed for this
    evaluation.  Returns one status per service, sorted by service name.
    An empty ``events`` iterable yields an empty tuple.
    """
    if not isinstance(config, RetryBudgetConfig):
        raise TypeError("config must be a RetryBudgetConfig")
    _require_number("now", now)
    validated = [_validate_event(event) for event in events]

    window_start = now - config.window_seconds
    by_service: dict[str, list[RetryEvent]] = {}
    for event in validated:
        if event.timestamp > now:
            raise ValueError("event timestamp lies after now")
        by_service.setdefault(event.service, []).append(event)

    statuses = []
    for service in sorted(by_service):
        ordered = sorted(by_service[service], key=lambda e: (e.timestamp, e.is_retry))
        in_window = [e for e in ordered if e.timestamp > window_start]
        requests = len(in_window)
        retries = sum(1 for e in in_window if e.is_retry)
        ratio = retries / requests if requests else 0.0
        tripped = requests >= config.min_requests and ratio > config.max_retry_ratio
        reopen_at, state = _circuit_state(ordered, config, now, tripped)
        statuses.append(
            ServiceBudgetStatus(
                service=service,
                window_requests=requests,
                window_retries=retries,
                retry_ratio=ratio,
                circuit_state=state,
                reopen_at=reopen_at,
            )
        )
    return tuple(statuses)


def _circuit_state(
    ordered: list[RetryEvent],
    config: RetryBudgetConfig,
    now: float,
    tripped: bool,
) -> tuple[float | None, str]:
    """Return ``(reopen_at, state)`` for one service.

    An open circuit is anchored at the newest event where the budget was
    exceeded within the window ending at that event.  Recovery is then
    deterministic: after ``cooldown_seconds`` the circuit is half-open.
    """
    opened_at = _last_trip_time(ordered, config)
    if tripped:
        opened_at = now if opened_at is None else max(opened_at, now)
    if opened_at is None:
        return None, CIRCUIT_CLOSED
    reopen_at = opened_at + config.cooldown_seconds
    if not tripped and now >= reopen_at:
        return None, CIRCUIT_HALF_OPEN
    return reopen_at, CIRCUIT_OPEN


def _last_trip_time(ordered: list[RetryEvent], config: RetryBudgetConfig) -> float | None:
    """Return the timestamp of the most recent event at which the budget was exceeded."""
    last: float | None = None
    for index, event in enumerate(ordered):
        window_start = event.timestamp - config.window_seconds
        window = [e for e in ordered[: index + 1] if e.timestamp > window_start]
        requests = len(window)
        if requests < config.min_requests:
            continue
        retries = sum(1 for e in window if e.is_retry)
        if retries / requests > config.max_retry_ratio:
            last = event.timestamp
    return last
