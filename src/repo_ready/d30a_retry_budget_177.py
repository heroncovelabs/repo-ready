"""Retry budget: sliding-window retry ratios against per-service error budgets.

Each service has a :class:`BudgetPolicy` describing a sliding window length,
the largest tolerated ratio of retries to requests inside that window, and the
minimum number of requests needed before the ratio is trusted.  Feeding a
stream of :class:`RetryEvent` values to :func:`evaluate_retry_budgets` replays
them in a deterministic order and reports every circuit transition plus the
final window state of each service.

The circuit of a service is open exactly while its window holds at least
``min_requests`` requests and the retry ratio exceeds ``max_retry_ratio``;
it closes again as soon as either condition stops holding.  The window at time
``t`` covers events with timestamps in ``(t - window_s, t]``.

Events are replayed sorted by ``(timestamp, service)``; events that tie on both
keep their input order, so equal inputs always produce identical reports.
Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BudgetPolicy",
    "CircuitTransition",
    "RetryBudgetReport",
    "RetryEvent",
    "ServiceWindow",
    "STATE_CLOSED",
    "STATE_OPEN",
    "evaluate_retry_budgets",
    "parse_events",
]

STATE_OPEN = "open"
STATE_CLOSED = "closed"

_SERVICE_RE = re.compile(r"[a-z0-9](?:[a-z0-9_.-]{0,62}[a-z0-9])?")
_RECORD_KEYS = frozenset({"service", "timestamp", "retry"})


def _check_service(service: object) -> str:
    if not isinstance(service, str):
        raise TypeError("service must be a string")
    if not _SERVICE_RE.fullmatch(service):
        raise ValueError("service must be 1-64 chars of [a-z0-9_.-], starting and ending alphanumeric")
    return service


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(frozen=True)
class RetryEvent:
    """One request to ``service`` at ``timestamp`` seconds; ``is_retry`` marks retries."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        if _check_number(self.timestamp, "timestamp") < 0:
            raise ValueError("timestamp must be non-negative")
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")


@dataclass(frozen=True)
class BudgetPolicy:
    """Error budget for one service.

    ``window_s`` must be positive, ``max_retry_ratio`` must lie in ``[0, 1)``
    and ``min_requests`` must be a positive integer.
    """

    window_s: float
    max_retry_ratio: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        if _check_number(self.window_s, "window_s") <= 0:
            raise ValueError("window_s must be positive")
        if not 0 <= _check_number(self.max_retry_ratio, "max_retry_ratio") < 1:
            raise ValueError("max_retry_ratio must be in [0, 1)")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an int")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")


@dataclass(frozen=True)
class CircuitTransition:
    """A circuit of ``service`` entering ``state`` at ``timestamp``."""

    service: str
    timestamp: float
    state: str
    requests: int
    retries: int
    ratio: float


@dataclass(frozen=True)
class ServiceWindow:
    """Window contents and circuit state of ``service`` after the last event."""

    service: str
    requests: int
    retries: int
    ratio: float
    state: str


@dataclass(frozen=True)
class RetryBudgetReport:
    """Transitions in replay order and final windows sorted by service."""

    transitions: tuple[CircuitTransition, ...]
    windows: tuple[ServiceWindow, ...]


def parse_events(records: Iterable[Mapping[str, object]]) -> list[RetryEvent]:
    """Convert mappings with exactly ``service``, ``timestamp`` and ``retry`` keys.

    Raises ``TypeError`` or ``ValueError`` naming the offending record index.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    events: list[RetryEvent] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        keys = set(record)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys)
            extra = sorted(str(key) for key in keys - _RECORD_KEYS)
            raise ValueError(f"record {index} has missing keys {missing} or unknown keys {extra}")
        try:
            events.append(
                RetryEvent(
                    service=record["service"],  # type: ignore[arg-type]
                    timestamp=record["timestamp"],  # type: ignore[arg-type]
                    is_retry=record["retry"],  # type: ignore[arg-type]
                )
            )
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return events


def _ratio(requests: int, retries: int) -> float:
    return retries / requests if requests else 0.0


def evaluate_retry_budgets(
    events: Iterable[RetryEvent],
    policies: Mapping[str, BudgetPolicy],
    default_policy: BudgetPolicy | None = None,
) -> RetryBudgetReport:
    """Replay ``events`` and report circuit transitions and final windows.

    Services missing from ``policies`` use ``default_policy``; without one they
    raise ``ValueError``.  Every service starts with a closed circuit.
    """
    if not isinstance(policies, Mapping):
        raise TypeError("policies must be a mapping")
    for service, policy in policies.items():
        _check_service(service)
        if not isinstance(policy, BudgetPolicy):
            raise TypeError("policies values must be BudgetPolicy instances")
    if default_policy is not None and not isinstance(default_policy, BudgetPolicy):
        raise TypeError("default_policy must be a BudgetPolicy or None")
    if isinstance(events, (str, bytes, Mapping)):
        raise TypeError("events must be an iterable of RetryEvent")

    ordered = list(events)
    resolved: dict[str, BudgetPolicy] = {}
    for index, event in enumerate(ordered):
        if not isinstance(event, RetryEvent):
            raise TypeError(f"event {index} must be a RetryEvent")
        policy = policies.get(event.service, default_policy)
        if policy is None:
            raise ValueError(f"event {index}: no policy for service {event.service!r}")
        resolved[event.service] = policy
    ordered.sort(key=lambda event: (event.timestamp, event.service))

    windows: dict[str, deque[RetryEvent]] = {}
    retries: dict[str, int] = {}
    states: dict[str, str] = {}
    transitions: list[CircuitTransition] = []

    for event in ordered:
        policy = resolved[event.service]
        window = windows.setdefault(event.service, deque())
        window.append(event)
        retries[event.service] = retries.get(event.service, 0) + event.is_retry
        cutoff = event.timestamp - policy.window_s
        while window and window[0].timestamp <= cutoff:
            retries[event.service] -= window.popleft().is_retry

        count = len(window)
        ratio = _ratio(count, retries[event.service])
        breached = count >= policy.min_requests and ratio > policy.max_retry_ratio
        state = STATE_OPEN if breached else STATE_CLOSED
        if state != states.get(event.service, STATE_CLOSED):
            transitions.append(
                CircuitTransition(
                    service=event.service,
                    timestamp=event.timestamp,
                    state=state,
                    requests=count,
                    retries=retries[event.service],
                    ratio=ratio,
                )
            )
        states[event.service] = state

    final = tuple(
        ServiceWindow(
            service=service,
            requests=len(windows[service]),
            retries=retries[service],
            ratio=_ratio(len(windows[service]), retries[service]),
            state=states[service],
        )
        for service in sorted(windows)
    )
    return RetryBudgetReport(transitions=tuple(transitions), windows=final)
