"""Sliding-window retry budgets with deterministic circuit-open transitions.

Each service has an :class:`ErrorBudget` that caps the share of retried
requests (the *retry ratio*) observed inside a sliding time window. A
:class:`RetryBudgetTracker` consumes :class:`RequestRecord` events and drives a
small circuit state machine per service:

- ``closed``: traffic flows. Once the window holds at least ``min_requests``
  samples and its retry ratio is greater than ``max_retry_ratio``, the circuit
  opens.
- ``open``: retries are blocked. After ``cooldown_seconds`` the circuit moves to
  ``half_open``.
- ``half_open``: probe traffic recorded since the cooldown ended is evaluated
  once it holds ``min_requests`` samples. A ratio within budget closes the
  circuit again; otherwise it reopens for another cooldown.

Transitions depend only on the timestamps and inputs supplied, never on the
wall clock. Timestamps must be non-decreasing per service; out-of-order events
are rejected rather than silently reordered. Invalid arguments raise
``TypeError`` when the type is wrong and ``ValueError`` when the value is wrong.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Optional

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"
CIRCUIT_STATES: tuple[str, ...] = (CLOSED, OPEN, HALF_OPEN)


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent as a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class ErrorBudget:
    """Retry budget for one service.

    ``max_retry_ratio`` is in ``(0, 1]``, ``window_seconds`` is ``> 0``,
    ``min_requests`` is ``>= 1`` and ``cooldown_seconds`` is ``>= 0``.
    """

    service: str
    max_retry_ratio: float
    window_seconds: float
    min_requests: int
    cooldown_seconds: float = 0.0

    def __post_init__(self) -> None:
        _require_str("service", self.service)
        ratio = _require_number("max_retry_ratio", self.max_retry_ratio)
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f"max_retry_ratio must be in (0, 1], got {ratio}")
        window = _require_number("window_seconds", self.window_seconds)
        if window <= 0.0:
            raise ValueError(f"window_seconds must be > 0, got {window}")
        _require_int("min_requests", self.min_requests, 1)
        cooldown = _require_number("cooldown_seconds", self.cooldown_seconds)
        if cooldown < 0.0:
            raise ValueError(f"cooldown_seconds must be >= 0, got {cooldown}")
        object.__setattr__(self, "max_retry_ratio", ratio)
        object.__setattr__(self, "window_seconds", window)
        object.__setattr__(self, "cooldown_seconds", cooldown)


@dataclass(frozen=True)
class RequestRecord:
    """One request attempt observed for ``service`` at ``timestamp`` seconds."""

    timestamp: float
    service: str
    is_retry: bool

    def __post_init__(self) -> None:
        timestamp = _require_number("timestamp", self.timestamp)
        if timestamp < 0.0:
            raise ValueError(f"timestamp must be >= 0, got {timestamp}")
        _require_str("service", self.service)
        _require_bool("is_retry", self.is_retry)
        object.__setattr__(self, "timestamp", timestamp)


@dataclass(frozen=True)
class CircuitSnapshot:
    """State of one service's circuit at a point in time.

    For ``closed`` and ``half_open`` the counts describe the current decision
    window (sliding window or probe traffic). For ``open`` they describe the
    window that tripped the circuit, and ``opened_at`` is set.
    """

    service: str
    state: str
    sample_size: int
    retry_count: int
    retry_ratio: float
    opened_at: Optional[float]


@dataclass
class _ServiceState:
    budget: ErrorBudget
    state: str = CLOSED
    opened_at: Optional[float] = None
    trip_samples: int = 0
    trip_retries: int = 0
    last_seen: Optional[float] = None
    events: deque = field(default_factory=deque)


def _counts(events: deque) -> tuple[int, int]:
    retries = sum(1 for _, is_retry in events if is_retry)
    return len(events), retries


def _ratio(samples: int, retries: int) -> float:
    return retries / samples if samples else 0.0


class RetryBudgetTracker:
    """Track retry ratios per service and drive each service's circuit state."""

    def __init__(self, budgets: Iterable[ErrorBudget] = ()) -> None:
        if isinstance(budgets, (str, bytes)) or not isinstance(budgets, Iterable):
            raise TypeError("budgets must be an iterable of ErrorBudget")
        self._states: dict[str, _ServiceState] = {}
        for budget in budgets:
            if not isinstance(budget, ErrorBudget):
                raise TypeError(
                    f"budgets must contain ErrorBudget items, got {type(budget).__name__}"
                )
            if budget.service in self._states:
                raise ValueError(f"duplicate budget for service {budget.service!r}")
            self._states[budget.service] = _ServiceState(budget=budget)

    def services(self) -> tuple[str, ...]:
        """Return the tracked service names in sorted order."""
        return tuple(sorted(self._states))

    def _lookup(self, service: object) -> _ServiceState:
        name = _require_str("service", service)
        state = self._states.get(name)
        if state is None:
            raise ValueError(f"no error budget configured for service {name!r}")
        return state

    @staticmethod
    def _check_time(state: _ServiceState, service: str, now: float) -> None:
        if state.last_seen is not None and now < state.last_seen:
            raise ValueError(
                f"timestamp {now} for service {service!r} is earlier than "
                f"previously seen {state.last_seen}"
            )

    def record(self, record: RequestRecord) -> CircuitSnapshot:
        """Store one request record, advance the circuit and return its snapshot."""
        if not isinstance(record, RequestRecord):
            raise TypeError(
                f"record must be a RequestRecord, got {type(record).__name__}"
            )
        state = self._lookup(record.service)
        self._check_time(state, record.service, record.timestamp)
        state.last_seen = record.timestamp
        state.events.append((record.timestamp, record.is_retry))
        _advance(state, record.timestamp)
        return _snapshot(record.service, state)

    def snapshot(self, service: str, now: float) -> CircuitSnapshot:
        """Advance ``service`` to time ``now`` and return its circuit snapshot."""
        state = self._lookup(service)
        at = _require_number("now", now)
        if at < 0.0:
            raise ValueError(f"now must be >= 0, got {at}")
        self._check_time(state, service, at)
        state.last_seen = at
        _advance(state, at)
        return _snapshot(service, state)

    def snapshots(self, now: float) -> tuple[CircuitSnapshot, ...]:
        """Advance every tracked service to ``now``; results sorted by service."""
        return tuple(self.snapshot(name, now) for name in self.services())


def _advance(state: _ServiceState, now: float) -> None:
    budget = state.budget
    events = state.events
    if state.state == OPEN:
        opened_at = state.opened_at if state.opened_at is not None else now
        half_open_at = opened_at + budget.cooldown_seconds
        # Events before the cooldown ends can never be probes; drop them.
        while events and events[0][0] < half_open_at:
            events.popleft()
        if now >= half_open_at:
            state.state = HALF_OPEN
    if state.state == HALF_OPEN:
        samples, retries = _counts(events)
        if samples >= budget.min_requests:
            if _ratio(samples, retries) <= budget.max_retry_ratio:
                state.state = CLOSED
                state.opened_at = None
                events.clear()
            else:
                _open(state, now, samples, retries)
    elif state.state == CLOSED:
        cutoff = now - budget.window_seconds
        while events and events[0][0] <= cutoff:
            events.popleft()
        samples, retries = _counts(events)
        if samples >= budget.min_requests and _ratio(samples, retries) > budget.max_retry_ratio:
            _open(state, now, samples, retries)


def _open(state: _ServiceState, now: float, samples: int, retries: int) -> None:
    state.state = OPEN
    state.opened_at = now
    state.trip_samples = samples
    state.trip_retries = retries
    state.events.clear()
    if state.budget.cooldown_seconds == 0.0:  # no cooldown: probe immediately
        state.state = HALF_OPEN


def _snapshot(service: str, state: _ServiceState) -> CircuitSnapshot:
    if state.state == OPEN:
        samples, retries = state.trip_samples, state.trip_retries
    else:
        samples, retries = _counts(state.events)
    return CircuitSnapshot(
        service=service,
        state=state.state,
        sample_size=samples,
        retry_count=retries,
        retry_ratio=_ratio(samples, retries),
        opened_at=state.opened_at,
    )
