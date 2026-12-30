"""Sliding-window retry budget tracking with deterministic circuit transitions.

A :class:`RetryBudget` tracks, per service, how many requests were observed and
how many of them were retries inside a sliding time window.  The retry ratio
(``retries / requests``) is compared against an error budget expressed as a
maximum retry ratio.  When the ratio exceeds the budget the circuit opens; it
closes again once the window ratio drops back to or below the budget.

Everything is deterministic: time is supplied by the caller as a number of
seconds (no wall-clock reads), and all listings are sorted by service name.

Window semantics: an event at time ``t`` is inside the window evaluated at
``now`` when ``now - window_seconds < t <= now`` (the lower bound is exclusive).
Events with ``t`` later than ``now`` are rejected at record time to keep the
timeline monotonic.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Deque

CIRCUIT_CLOSED = "closed"
CIRCUIT_OPEN = "open"

MAX_SERVICE_NAME_LENGTH = 128


@dataclass(frozen=True)
class ServicePolicy:
    """Error budget policy for one service.

    ``max_retry_ratio`` is the largest tolerated ``retries / requests`` ratio
    inside the window, with ``0 <= max_retry_ratio <= 1``.  ``window_seconds``
    must be a positive finite number.  ``min_requests`` is the number of
    requests that must be observed in the window before the circuit may open,
    so a single early retry cannot trip the circuit.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int = 1

    def __post_init__(self) -> None:
        _validate_service(self.service)
        _validate_ratio(self.max_retry_ratio)
        _validate_window(self.window_seconds)
        _validate_min_requests(self.min_requests)


@dataclass(frozen=True)
class WindowSnapshot:
    """Retry statistics for one service at one evaluation time."""

    service: str
    now: float
    requests: int
    retries: int
    retry_ratio: float
    max_retry_ratio: float
    circuit: str

    @property
    def is_open(self) -> bool:
        """Return ``True`` when the circuit is open."""
        return self.circuit == CIRCUIT_OPEN


@dataclass(frozen=True)
class RetryEvent:
    """One observed request, optionally flagged as a retry."""

    service: str
    timestamp: float
    is_retry: bool = False

    def __post_init__(self) -> None:
        _validate_service(self.service)
        _validate_time(self.timestamp, "timestamp")
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")


@dataclass
class _ServiceState:
    policy: ServicePolicy
    events: Deque[tuple[float, bool]] = field(default_factory=deque)
    last_timestamp: float | None = None


class RetryBudget:
    """Track retry ratios for several services against their error budgets.

    Events must be recorded in non-decreasing timestamp order per service;
    out-of-order events raise ``ValueError``.  Events older than the window
    are pruned as evaluation advances.
    """

    def __init__(self, policies: Iterable[ServicePolicy] = ()) -> None:
        self._states: dict[str, _ServiceState] = {}
        for policy in policies:
            self.register(policy)

    def register(self, policy: ServicePolicy) -> None:
        """Add a service policy.  Duplicate service names raise ``ValueError``."""
        if not isinstance(policy, ServicePolicy):
            raise TypeError("policy must be a ServicePolicy")
        if policy.service in self._states:
            raise ValueError(f"service already registered: {policy.service}")
        self._states[policy.service] = _ServiceState(policy=policy)

    def services(self) -> tuple[str, ...]:
        """Return registered service names in sorted order."""
        return tuple(sorted(self._states))

    def record(self, event: RetryEvent) -> None:
        """Record one request for a registered service."""
        if not isinstance(event, RetryEvent):
            raise TypeError("event must be a RetryEvent")
        state = self._state_for(event.service)
        if state.last_timestamp is not None and event.timestamp < state.last_timestamp:
            raise ValueError(
                f"out-of-order event for {event.service}: "
                f"{event.timestamp} < {state.last_timestamp}"
            )
        state.last_timestamp = event.timestamp
        state.events.append((event.timestamp, event.is_retry))

    def record_many(self, events: Iterable[RetryEvent]) -> None:
        """Record several events in order; stops at the first invalid event."""
        for event in events:
            self.record(event)

    def snapshot(self, service: str, now: float) -> WindowSnapshot:
        """Evaluate the window for ``service`` at time ``now``.

        Prunes events that fell out of the window.  The circuit is open when
        the window holds at least ``min_requests`` requests and the retry
        ratio is strictly greater than ``max_retry_ratio``.
        """
        _validate_time(now, "now")
        state = self._state_for(service)
        policy = state.policy
        if state.last_timestamp is not None and now < state.last_timestamp:
            raise ValueError("now must not be earlier than the last recorded event")
        cutoff = now - policy.window_seconds
        while state.events and state.events[0][0] <= cutoff:
            state.events.popleft()
        requests = len(state.events)
        retries = sum(1 for _, is_retry in state.events if is_retry)
        ratio = retries / requests if requests else 0.0
        open_circuit = requests >= policy.min_requests and ratio > policy.max_retry_ratio
        return WindowSnapshot(
            service=service,
            now=now,
            requests=requests,
            retries=retries,
            retry_ratio=ratio,
            max_retry_ratio=policy.max_retry_ratio,
            circuit=CIRCUIT_OPEN if open_circuit else CIRCUIT_CLOSED,
        )

    def snapshots(self, now: float) -> tuple[WindowSnapshot, ...]:
        """Evaluate every registered service at ``now``, sorted by service name."""
        return tuple(self.snapshot(name, now) for name in self.services())

    def _state_for(self, service: str) -> _ServiceState:
        _validate_service(service)
        state = self._states.get(service)
        if state is None:
            raise KeyError(f"unknown service: {service}")
        return state


def _validate_service(service: object) -> None:
    if not isinstance(service, str):
        raise TypeError("service must be a str")
    if not service.strip():
        raise ValueError("service must be a non-empty string")
    if len(service) > MAX_SERVICE_NAME_LENGTH:
        raise ValueError(f"service must be at most {MAX_SERVICE_NAME_LENGTH} characters")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in service):
        raise ValueError("service must not contain control characters")


def _validate_ratio(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("max_retry_ratio must be a number")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("max_retry_ratio must be within [0, 1]")


def _validate_window(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("window_seconds must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("window_seconds must be a positive finite number")


def _validate_min_requests(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("min_requests must be an int")
    if value < 1:
        raise ValueError("min_requests must be at least 1")


def _validate_time(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
