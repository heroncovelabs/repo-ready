"""Sliding-window retry budget tracker with deterministic circuit transitions.

Each service gets a circuit that is ``OPEN`` while the retry ratio observed in
the last ``window_seconds`` exceeds ``max_retry_ratio`` (and at least
``min_requests`` requests fall inside the window); otherwise it is ``CLOSED``.
The state depends only on the recorded observations and their timestamps, so
identical input always yields identical transitions.

Timestamps are caller-supplied numbers (for example seconds from a monotonic
clock).  Per service they must be non-decreasing; ``replay`` sorts a batch of
observations into a canonical order before applying it.  Only the standard
library is used.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, Iterable, Optional, Tuple

__all__ = [
    "CircuitState",
    "CircuitTransition",
    "RetryBudgetPolicy",
    "RetryBudgetTracker",
    "RetryObservation",
    "WindowSnapshot",
    "replay",
]

DEFAULT_WINDOW_SECONDS = 60.0
DEFAULT_MAX_RETRY_RATIO = 0.2
DEFAULT_MIN_REQUESTS = 10


class CircuitState(str, Enum):
    """Circuit state for one service."""

    CLOSED = "closed"
    OPEN = "open"


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_service(service: object) -> str:
    if not isinstance(service, str):
        raise TypeError(f"service must be a str, not {type(service).__name__}")
    if not service.strip():
        raise ValueError("service must be a non-empty string")
    return service


def _check_timestamp(timestamp: object) -> float:
    number = _check_number("timestamp", timestamp)
    if number < 0:
        raise ValueError("timestamp must be non-negative")
    return number


@dataclass(frozen=True)
class RetryBudgetPolicy:
    """Thresholds that define the retry budget for every service."""

    window_seconds: float = DEFAULT_WINDOW_SECONDS
    max_retry_ratio: float = DEFAULT_MAX_RETRY_RATIO
    min_requests: int = DEFAULT_MIN_REQUESTS

    def __post_init__(self) -> None:
        window = _check_number("window_seconds", self.window_seconds)
        if window <= 0:
            raise ValueError("window_seconds must be positive")
        ratio = _check_number("max_retry_ratio", self.max_retry_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("max_retry_ratio must be between 0 and 1")
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an int")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")


@dataclass(frozen=True)
class RetryObservation:
    """One request outcome for ``service`` at ``timestamp``."""

    service: str
    timestamp: float
    is_retry: bool

    def __post_init__(self) -> None:
        _check_service(self.service)
        _check_timestamp(self.timestamp)
        if not isinstance(self.is_retry, bool):
            raise TypeError("is_retry must be a bool")


@dataclass(frozen=True)
class WindowSnapshot:
    """Retry statistics for one service at a point in time."""

    service: str
    timestamp: float
    requests: int
    retries: int
    retry_ratio: float
    state: CircuitState


@dataclass(frozen=True)
class CircuitTransition:
    """A change of circuit state for one service."""

    service: str
    timestamp: float
    previous: CircuitState
    current: CircuitState


class RetryBudgetTracker:
    """Track retry ratios per service and report circuit transitions."""

    def __init__(self, policy: Optional[RetryBudgetPolicy] = None) -> None:
        if policy is None:
            policy = RetryBudgetPolicy()
        if not isinstance(policy, RetryBudgetPolicy):
            raise TypeError("policy must be a RetryBudgetPolicy")
        self._policy = policy
        self._events: Dict[str, Deque[Tuple[float, bool]]] = {}
        self._states: Dict[str, CircuitState] = {}
        self._last: Dict[str, float] = {}

    @property
    def policy(self) -> RetryBudgetPolicy:
        return self._policy

    def services(self) -> Tuple[str, ...]:
        """Return the tracked service names in sorted order."""
        return tuple(sorted(self._events))

    def record(self, service: str, timestamp: float, is_retry: bool) -> Optional[CircuitTransition]:
        """Record one request outcome.

        Returns the ``CircuitTransition`` caused by this record, or ``None`` when
        the circuit state did not change.  Raises ``ValueError`` if ``timestamp``
        is earlier than the last timestamp recorded for ``service``.
        """
        observation = RetryObservation(service, timestamp, is_retry)
        name = observation.service
        when = float(observation.timestamp)
        last = self._last.get(name)
        if last is not None and when < last:
            raise ValueError(f"timestamp {when} is earlier than last timestamp {last} for {name!r}")
        events = self._events.setdefault(name, deque())
        events.append((when, observation.is_retry))
        self._last[name] = when
        self._evict(events, when)
        snapshot = self.snapshot(name, when)
        previous = self._states.get(name, CircuitState.CLOSED)
        self._states[name] = snapshot.state
        if snapshot.state is previous:
            return None
        return CircuitTransition(name, when, previous, snapshot.state)

    def snapshot(self, service: str, now: float) -> WindowSnapshot:
        """Return the window statistics for ``service`` as of ``now``.

        Events with ``timestamp <= now - window_seconds`` fall out of the window.
        ``now`` must not be earlier than the last timestamp recorded for the
        service.  Unknown services report zero requests and a closed circuit.
        """
        name = _check_service(service)
        when = _check_timestamp(now)
        last = self._last.get(name)
        if last is not None and when < last:
            raise ValueError(f"now {when} is earlier than last timestamp {last} for {name!r}")
        cutoff = when - self._policy.window_seconds
        events = [event for event in self._events.get(name, ()) if event[0] > cutoff]
        requests = len(events)
        retries = sum(1 for _, is_retry in events if is_retry)
        ratio = retries / requests if requests else 0.0
        open_circuit = requests >= self._policy.min_requests and ratio > self._policy.max_retry_ratio
        state = CircuitState.OPEN if open_circuit else CircuitState.CLOSED
        return WindowSnapshot(name, when, requests, retries, ratio, state)

    def _evict(self, events: Deque[Tuple[float, bool]], now: float) -> None:
        cutoff = now - self._policy.window_seconds
        while events and events[0][0] <= cutoff:
            events.popleft()


def replay(
    observations: Iterable[RetryObservation],
    policy: Optional[RetryBudgetPolicy] = None,
) -> Tuple[CircuitTransition, ...]:
    """Apply a batch of observations in canonical order and return transitions.

    Observations are sorted by ``(timestamp, service, is_retry)`` so the result
    does not depend on the order of the input.  Non-``RetryObservation`` items
    raise ``TypeError``.  An empty input returns an empty tuple.
    """
    items = list(observations)
    for item in items:
        if not isinstance(item, RetryObservation):
            raise TypeError("observations must contain RetryObservation items")
    ordered = sorted(items, key=lambda o: (float(o.timestamp), o.service, o.is_retry))
    tracker = RetryBudgetTracker(policy)
    transitions = []
    for item in ordered:
        transition = tracker.record(item.service, item.timestamp, item.is_retry)
        if transition is not None:
            transitions.append(transition)
    return tuple(transitions)
